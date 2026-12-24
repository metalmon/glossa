//! Injectable network-filesystem detector.
//!
//! The state-dir separation (see `root.rs`) assumes the state directory lives on local disk:
//! file locks, atomic rename and SQLite WAL are unreliable on network filesystems and
//! reintroduce the corruption that separation avoids. This module detects that case behind a
//! trait so the warning logic (Task 9/11) is unit-testable without a real SMB/NFS mount.
//!
//! **A second caller now depends on the same answer: per-root watchability.** A filesystem watcher
//! must never be registered on a network root — it reports some directories and not others, and
//! partial reporting is worse than none because it looks like it works. That raised the stakes on
//! being wrong: the state-dir warning treats `Local` and `Unknown` alike, so an over-eager `Local`
//! cost nothing there, and costs correctness here. Hence `kind_from_magic`'s two whitelists and its
//! `Unknown` fallthrough.
//!
//! **Object storage is covered by the FUSE arm, not by a magic of its own.** S3 has no `f_type`:
//! s3fs, goofys, rclone and mountpoint-s3 all present as FUSE, so such a root classifies `Network`
//! and is not watched — which is the right answer, since no events arrive from a bucket. The cost is
//! that genuinely local FUSE mounts (ntfs-3g on a local disk, encfs over a local directory) are
//! classified `Network` too and lose the watcher. Latency only, and the safe direction.
//!
//! **Accepted gap, Windows:** classification there is `GetDriveTypeW`, and what an object-storage
//! mount reports depends on the tool — mapped as a network drive it answers `DRIVE_REMOTE`, but some
//! tools mount as `DRIVE_FIXED` and then classify `Local`. A watcher would be registered on
//! something that delivers no events. No path inspection can tell those apart.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsKind {
    Local,
    Network,
    Unknown,
}

/// Injectable so tests can assert the warning logic without a real SMB/NFS mount.
pub trait FsDetector {
    fn classify(&self, path: &std::path::Path) -> FsKind;
}

// These f_type magics and `kind_from_magic` are live on the production target (Linux, via the
// `statfs` call below) and in the unit tests on every target; they are dead only in a non-test
// build on a non-Linux dev host, hence the `allow(dead_code)`.
/// NFS (`statfs.f_type` on a mounted NFS export).
#[allow(dead_code)]
const NFS_SUPER_MAGIC: u64 = 0x6969;
/// SMB (older SMB1/CIFS client magic).
#[allow(dead_code)]
const SMB_SUPER_MAGIC: u64 = 0x517b;
/// CIFS/SMB2 client magic (Linux `cifs.ko`).
#[allow(dead_code)]
const CIFS_MAGIC_NUMBER: u64 = 0xff534d42;
/// FUSE (covers sshfs/rclone-mounted network shares presented as FUSE).
#[allow(dead_code)]
const FUSE_SUPER_MAGIC: u64 = 0x65735546;
/// 9p — a protocol over a transport, used for host filesystem access from VMs and WSL2. Network by
/// nature, and newly classified as such: with the old `Local` fallthrough it answered "local disk",
/// which also meant a state directory on 9p drew no warning about locks and atomic rename.
#[allow(dead_code)]
const V9FS_MAGIC: u64 = 0x01021997;

// The LOCAL whitelist. It exists because the fallthrough is `Unknown`: without naming these, no
// Linux root would ever be watchable. Values from `linux/magic.h`.
/// ext2, ext3 and ext4 all report this.
#[allow(dead_code)]
const EXT4_SUPER_MAGIC: u64 = 0xEF53;
#[allow(dead_code)]
const XFS_SUPER_MAGIC: u64 = 0x58465342;
#[allow(dead_code)]
const BTRFS_SUPER_MAGIC: u64 = 0x9123683E;
#[allow(dead_code)]
const TMPFS_MAGIC: u64 = 0x01021994;
#[allow(dead_code)]
const RAMFS_MAGIC: u64 = 0x858458f6;
/// A container's merged root. Local in the sense that matters here — its own change notification
/// works — even though its layers may come from anywhere.
#[allow(dead_code)]
const OVERLAYFS_SUPER_MAGIC: u64 = 0x794c7630;

/// Pure `f_type` magic -> `FsKind` mapping, factored out of the `statfs` call so it is
/// unit-testable without a syscall (and without `cfg(target_os = "linux")`).
///
/// **Both arms are whitelists; the fallthrough is `Unknown`.** It used to be `Local`, which meant
/// every filesystem absent from the network arm — 9p, GlusterFS, Lustre, AFS, BeeGFS — answered
/// "local disk". That is safe for the state-dir warning, whose `Local | Unknown` arm treats the two
/// alike, but not for the per-root watchability decision built on top of it: a filesystem watcher
/// registered on a share reports some directories and not others, and partial reporting is worse
/// than none because it looks like it works. Being wrong towards `Unknown` costs latency until the
/// next scheduled pass; being wrong towards `Local` costs correctness.
///
/// **Adding a filesystem to the local arm is how a root becomes watchable.** Magics are from the
/// kernel's `linux/magic.h`; do not add one from memory.
#[allow(dead_code)]
fn kind_from_magic(magic: u64) -> FsKind {
    match magic {
        NFS_SUPER_MAGIC | SMB_SUPER_MAGIC | CIFS_MAGIC_NUMBER | FUSE_SUPER_MAGIC | V9FS_MAGIC => {
            FsKind::Network
        }
        EXT4_SUPER_MAGIC
        | XFS_SUPER_MAGIC
        | BTRFS_SUPER_MAGIC
        | TMPFS_MAGIC
        | RAMFS_MAGIC
        | OVERLAYFS_SUPER_MAGIC => FsKind::Local,
        _ => FsKind::Unknown,
    }
}

/// Real detector: `statfs` magic on Linux, `Unknown` on every other target (the warning simply
/// never fires there; the production deployment target is Linux).
pub struct SysFsDetector;

impl FsDetector for SysFsDetector {
    fn classify(&self, path: &std::path::Path) -> FsKind {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::ffi::OsStrExt;
            let Ok(cpath) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
                return FsKind::Unknown;
            };
            // SAFETY: zeroed statfs is a valid POD; we only read f_type after a success return.
            let mut st: libc::statfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statfs(cpath.as_ptr(), &mut st) } != 0 {
                return FsKind::Unknown;
            }
            kind_from_magic(st.f_type as u64)
        }
        #[cfg(windows)]
        {
            kind_from_windows_path(path)
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            let _ = path;
            FsKind::Unknown
        }
    }
}

/// Windows classification: the path's PREFIX decides, and only a drive letter needs a syscall.
///
/// Parsed through `std::path::Prefix` rather than by matching on the string, because the extended
/// forms matter and string matching gets them wrong: `\\?\UNC\server\share` is a share while
/// `\\?\C:\x` is a disk, and both begin with the same four characters.
///
/// A relative path answers `Unknown` — there is no drive to ask about, and guessing the process's
/// current drive would be classifying something the caller did not name.
#[cfg(windows)]
fn kind_from_windows_path(path: &std::path::Path) -> FsKind {
    use std::path::{Component, Prefix};
    use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;
    // The DRIVE_* values live under `System::WindowsProgramming`, not beside `GetDriveTypeW` —
    // hence the second feature in `Cargo.toml`.
    use windows_sys::Win32::System::WindowsProgramming::{
        DRIVE_FIXED, DRIVE_RAMDISK, DRIVE_REMOTE,
    };

    let Some(Component::Prefix(prefix)) = path.components().next() else {
        return FsKind::Unknown;
    };
    let disk = match prefix.kind() {
        // A share is a share however it is spelled; no call needed.
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => return FsKind::Network,
        Prefix::Disk(d) | Prefix::VerbatimDisk(d) => d,
        // A device namespace path (`\\.\PhysicalDrive0`) is not a corpus root.
        Prefix::DeviceNS(..) | Prefix::Verbatim(..) => return FsKind::Unknown,
    };
    // `GetDriveTypeW` wants a root like `C:\`, NUL-terminated and wide.
    let root: Vec<u16> = [disk as u16, b':' as u16, b'\\' as u16, 0].to_vec();
    // SAFETY: `root` is a NUL-terminated UTF-16 buffer that outlives the call.
    match unsafe { GetDriveTypeW(root.as_ptr()) } {
        DRIVE_REMOTE => FsKind::Network,
        DRIVE_FIXED | DRIVE_RAMDISK => FsKind::Local,
        // DRIVE_REMOVABLE, DRIVE_CDROM, DRIVE_NO_ROOT_DIR, DRIVE_UNKNOWN: not something to put a
        // recursive watch on, and not something to call local either.
        _ => FsKind::Unknown,
    }
}

/// Returns `Some(warning)` when the state-dir is on a network filesystem; `None` otherwise. Pure
/// over the detector so it is fully unit-testable.
pub fn state_dir_network_warning(
    det: &dyn FsDetector,
    state_base: &std::path::Path,
) -> Option<String> {
    match det.classify(state_base) {
        FsKind::Network => Some(format!(
            "state-dir {} appears to be on a NETWORK filesystem — file locks, atomic rename and \
             SQLite WAL are unreliable there and reintroduce the corruption this separation avoids. \
             Point --state-dir at LOCAL disk.",
            state_base.display()
        )),
        FsKind::Local | FsKind::Unknown => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    /// The Windows arm, as far as it can be asserted without provisioning drives: a UNC path is a
    /// share by inspection, a relative path names no drive, and the system drive is fixed.
    #[test]
    #[cfg(windows)]
    fn a_unc_path_is_network_and_a_relative_one_is_unknown() {
        assert_eq!(
            kind_from_windows_path(Path::new(r"\\server\share\corpus")),
            FsKind::Network,
            "a UNC path is a share without asking the OS"
        );
        assert_eq!(
            kind_from_windows_path(Path::new(r"\\?\UNC\server\share\corpus")),
            FsKind::Network,
            "and so is its extended-length spelling, which string matching would call a disk"
        );
        assert_eq!(
            kind_from_windows_path(Path::new(r"corpus\docs")),
            FsKind::Unknown,
            "a relative path names no drive to classify"
        );
        // The drive the test binary runs from is a fixed disk on every CI runner and dev box.
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(
            kind_from_windows_path(&cwd),
            FsKind::Local,
            "the working directory is on a fixed disk"
        );
    }

    /// A magic nobody matched must answer `Unknown`, not `Local`.
    ///
    /// `Local` was the fallthrough, which meant every filesystem absent from the table below —
    /// 9p, GlusterFS, Lustre, AFS, BeeGFS among them — classified as local disk. That is the one
    /// answer that cannot be given safely for something unrecognised: a filesystem watcher
    /// registered on a share reports some directories and not others, which looks like it works.
    ///
    /// Once the fallthrough stops answering `Local`, the magics that ARE local have to be named, or
    /// nothing is ever watchable. Values below are from the kernel's `linux/magic.h`, read on the
    /// Astra stand 2026-12-24 — not from memory.
    #[test]
    fn an_unrecognised_filesystem_is_unknown_rather_than_local() {
        assert_eq!(
            kind_from_magic(0xdeadbeef),
            FsKind::Unknown,
            "a magic nobody matched is Unknown: being wrong this way costs latency, the other way \
             puts a watcher on a share"
        );
        assert_eq!(kind_from_magic(0x01021997), FsKind::Network, "V9FS_MAGIC");

        // The local whitelist, which only exists because the fallthrough no longer covers it.
        for (magic, name) in [
            (0xEF53u64, "EXT4_SUPER_MAGIC (ext2/3/4)"),
            (0x58465342, "XFS_SUPER_MAGIC"),
            (0x9123683E, "BTRFS_SUPER_MAGIC"),
            (0x01021994, "TMPFS_MAGIC"),
            (0x858458f6, "RAMFS_MAGIC"),
            (0x794c7630, "OVERLAYFS_SUPER_MAGIC"),
        ] {
            assert_eq!(kind_from_magic(magic), FsKind::Local, "{name}");
        }

        // And the network ones already in the table are untouched.
        for (magic, name) in [
            (0x6969u64, "NFS_SUPER_MAGIC"),
            (0x517B, "SMB_SUPER_MAGIC"),
            (0xFF534D42, "CIFS_SUPER_MAGIC"),
            (0x65735546, "FUSE_SUPER_MAGIC"),
        ] {
            assert_eq!(kind_from_magic(magic), FsKind::Network, "{name}");
        }
    }

    struct Fake(FsKind);
    impl FsDetector for Fake {
        fn classify(&self, _p: &Path) -> FsKind {
            self.0
        }
    }

    #[test]
    fn warns_on_network_state_dir() {
        let w = state_dir_network_warning(&Fake(FsKind::Network), &PathBuf::from("/mnt/x"));
        assert!(w.unwrap().to_lowercase().contains("network"));
    }
    #[test]
    fn silent_on_local_or_unknown() {
        assert!(
            state_dir_network_warning(&Fake(FsKind::Local), Path::new("/var/lib/glossa")).is_none()
        );
        assert!(
            state_dir_network_warning(&Fake(FsKind::Unknown), Path::new("/whatever")).is_none()
        );
    }

    /// Exercises the magic -> `FsKind` mapping directly (no syscall), so it runs on any target
    /// including this non-Linux build.
    #[test]
    fn kind_from_magic_classifies_known_network_fs_types() {
        for magic in [
            NFS_SUPER_MAGIC,
            SMB_SUPER_MAGIC,
            CIFS_MAGIC_NUMBER,
            FUSE_SUPER_MAGIC,
        ] {
            assert_eq!(kind_from_magic(magic), FsKind::Network);
        }
        // ext4 — an arbitrary local filesystem magic, not in the network set.
        assert_eq!(kind_from_magic(0xEF53), FsKind::Local);
    }
}
