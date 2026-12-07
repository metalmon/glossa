# glossa

glossa answers questions about a folder of documents, offline, with no vector database: lexical retrieval over the documents plus a small reasoning graph over the facts an agent has written down. This glossary fixes the words for that domain. Pick these words; the ones under _Avoid_ are the ones that have caused real confusion.

## Language

### The corpus

**Corpus**:
The documents glossa answers from, as the operator points at them.
_Avoid_: knowledge base, dataset

**Root**:
One source folder of a corpus, carrying a label. A corpus may have several.
_Avoid_: mount, drive, source

**Label**:
The name a root is served under. It prefixes every document key that comes from that root, so it is also how a caller restricts a search to one root.
_Avoid_: alias, namespace, prefix

**Document key**:
A document's address inside the corpus: its label followed by its path relative to that root. The thing a caller copies, not a filesystem path.
_Avoid_: filename, filepath

**Chunk**:
The smallest addressable piece of a document — a page of a PDF, a section of an Office file — addressed as a document key with an ordinal. Every chunk is addressable even when it carries no text.
_Avoid_: passage, fragment, block, snippet

**State**:
The rebuildable overlay glossa keeps beside a corpus: the index, the graph, the notes, the locks. Deleting it costs time, never information that was not already in the documents.
_Avoid_: cache, database, metadata

**Note**:
A file an agent writes into the state, addressed by the document it belongs to plus a filename. A note is content, not commentary: the note holding a scanned document's recognised text is that document's only text.
_Avoid_: annotation, comment, attachment

### The reasoning graph

**Node**:
One fact an agent has written down, typed by the ontology — a symptom, a cause, a resolution, a section.
_Avoid_: entity, record, vertex

**Grounding**:
The tie from a node to the chunk that evidences it. A node without one asserts something the corpus does not say.
_Avoid_: citation, reference, provenance

**Ontology**:
A corpus's declaration of which node types and relations it reasons with, and which relations carry reasoning rather than structure.
_Avoid_: schema, taxonomy, model

**Chain**:
A node's reasoning spine, followed through the relations that carry reasoning — cause to resolution.
_Avoid_: path, trail, sequence

**Bridge**:
A hop that leaves one document and continues in another because both name the same thing. Always reported, never silent.
_Avoid_: jump, link, join

### The agent surface

**Tool**:
One named capability a served corpus offers an agent.
_Avoid_: command, endpoint, function, action

**Catalog**:
The one declaration of every tool — its name, what it is for, the arguments it takes, what must be true for it to be offered, and which surfaces render it. A tool that is not in the catalog does not exist.
_Avoid_: registry (the file is named for it, the concept is this), manifest, schema

**Surface**:
One way tools are handed to a caller: the served corpus an agent connects to, the agent loop an evaluation drives, the command line a person types at. A surface decides how an answer is written, never what it says.
_Avoid_: client, transport, frontend

**Profile**:
Which tools a served corpus offers. A profile withholds tools; it is not an access-control decision about data.
_Avoid_: role, permission, mode

**Gate**:
The check that decides whether an answer is grounded enough in its cited chunks to be served, or whether to abstain.
_Avoid_: filter, validator, guard

**Core**:
The module that performs a tool's mechanics and honours the options it was given verbatim, with nothing added for anybody's benefit.
_Avoid_: engine (reserved: see below), backend, internals

**Tool surface**:
What a tool adds over its core so that an answer is usable by whoever asked: reaching notes as well as documents, checking a pattern before running it, windowing a match, saying why an answer is empty. Both the served corpus and the command line are clients of it.
_Avoid_: wrapper, layer, middleware

**Advisory**:
A named reason an answer is empty or thin — nothing matched, the pattern stops at the end of a line, the pattern is a regex and must not be taken literally. An advisory is a fact about the answer; its wording belongs to whoever is reading.
_Avoid_: hint, warning, message, error

**Renderer**:
How an answer is written out for one audience. The agent renderer writes for a model; the pipe renderer stays byte-compatible with the shell tools a human pipes into.
_Avoid_: formatter, view, serializer

**Anti-loop**:
The mechanism that answers a retrieval call which can only repeat what the reader has already seen with a steer instead of the same body.
_Avoid_: dedup (reserved: see below), throttle, rate limit

**Engine**:
The inference stack a binary was built against for its scoring models — the execution provider named in a release artifact and in the version string. Nothing to do with retrieval.
_Avoid_: core, provider, runtime

**Dedup**:
Collapsing byte-identical chunks so one of them occupies one slot of a result window. A property of the corpus, not of the reader — contrast **anti-loop**, which is about one reader's history.
_Avoid_: deduplication of results, near-duplicate detection
