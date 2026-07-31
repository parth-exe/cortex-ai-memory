# Memory Graph Agent

An LLM-powered conversational agent with long-term memory backed by a **Neo4j knowledge graph**. The agent decides what's worth remembering, stores it with embeddings and metadata (importance, stability, related entities), and retrieves it later using a **weighted semantic search** that combines vector similarity with importance, stability, and tag-match boosts.

This can be used with various LLM applications like ChatGPT, Claude MCP etc. 

## How it works

1. **Chat** — `chat_with_assistant` sends the user's message (plus retrieved memory context) to Groq's `openai/gpt-oss-20b` model via LangChain.
2. **Retrieval** — `WeightedMemoryRetriever` embeds the query with `all-MiniLM-L6-v2`, runs a Neo4j vector index search, then re-ranks results using:
   - `importance_weight` (very_high → low)
   - `stability_weight` (permanent → transient)
   - `tag_matches` between the query and stored memory tags
3. **Ingestion** — `ingest_text_to_memory_graph` asks the LLM to decide whether an input is worth storing. If so, it extracts `type`, `label`, `content`, `stability`, `importance`, and `related_entities`, chunks the content, embeds each chunk, and upserts it into Neo4j as a `Memory` node linked to `Entity` nodes via `RELATED_TO`.
4. **Reinforcement** — memories that get recalled have their `last_accessed` timestamp refreshed and `transient` memories are promoted to `stable`.

## Project structure

```
.
├── memory_agent.py       # Entry point: runs the chat/retrieval/ingestion loop         # System prompt for the assistant
└── src/
    ├── helper_func.py      # Chat, ingestion prompt, tag extraction, chunking
    ├── memory_graph.py      # Neo4j upsert logic (MemoryGraph class)
    └── weighted_retriever.py # Weighted vector search (WeightedMemoryRetriever class)
    └── prompts.py 
```

> Note: `memory_agent.py` and `weighted_retriever.py` import from `src.memory_graph` / `src.helper_func`, so make sure these files live under a `src/` package (with an `__init__.py`) relative to where you run the script.

## Prerequisites

- Python 3.10+
- Docker (for Neo4j)
- A [Groq API key](https://console.groq.com/keys)

## Setup

### 1. Clone / arrange files

Place `helper_func.py`, `memory_graph.py`, `weighted_retriever.py` & `prompts.py` inside a `src/` folder, and keep `memory_agent.py`  at the project root:

```bash
mkdir -p src
touch src/__init__.py
mv helper_func.py memory_graph.py weighted_retriever.py src/
```

### 2. Install dependencies

```bash
pip install langchain-groq sentence-transformers neo4j python-dotenv
```

Or with a `requirements.txt`:

```
langchain-groq
sentence-transformers
neo4j
python-dotenv
```

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password_here
```

## Running Neo4j with Docker

The retriever uses `db.index.vector.createNodeIndex`, a native vector index feature available in **Neo4j 5.13+** — no APOC or extra plugins required.

### Quick start (docker run)

```bash
docker run -d \
  --name memory-graph-neo4j \
  -p 7474:7474 \
  -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_neo4j_password_here \
  -v neo4j_data:/data \
  -v neo4j_logs:/logs \
  neo4j:5.15
```

- `7474` → Neo4j Browser (http://localhost:7474)
- `7687` → Bolt protocol (used by the `neo4j` Python driver)
- `NEO4J_AUTH` sets the initial `neo4j` user password — match this to `NEO4J_PASSWORD` in your `.env`.

### Using docker-compose

```yaml
# docker-compose.yml
services:
  neo4j:
    image: neo4j:5.15
    container_name: memory-graph-neo4j
    ports:
      - "7474:7474"
      - "7687:7687"
    environment:
      - NEO4J_AUTH=neo4j/your_neo4j_password_here
    volumes:
      - neo4j_data:/data
      - neo4j_logs:/logs

volumes:
  neo4j_data:
  neo4j_logs:
```

```bash
docker-compose up -d
```

### Useful Docker commands

```bash
# View logs
docker logs -f memory-graph-neo4j

# Stop the container
docker stop memory-graph-neo4j

# Start it again
docker start memory-graph-neo4j

# Remove the container (data persists in the named volume)
docker rm -f memory-graph-neo4j

# Open a Cypher shell inside the container
docker exec -it memory-graph-neo4j cypher-shell -u neo4j -p your_neo4j_password_here

# Wipe all data (careful — deletes the volume too)
docker rm -f memory-graph-neo4j
docker volume rm neo4j_data neo4j_logs
```

Once running, verify at **http://localhost:7474** using the `neo4j` user and the password you set.

## Usage

Edit `memory_agent.py` and replace the placeholder query:

```python
test_queries = [
    """What did I tell you about my trip to Japan?""",
]
```

Then run:

```bash
python memory_agent.py
```

Each query will:
1. Retrieve the top-k weighted-relevant memories from Neo4j.
2. Generate an assistant response grounded in that context.
3. Attempt to ingest the query itself as a new memory (if the LLM decides it's worth storing).
4. Reinforce (bump `last_accessed`, promote stability of) any memories that were retrieved.

### Ingesting arbitrary text

You can also ingest text directly (e.g., from an upload) without going through chat:

```python
from src.helper_func import ingest_text_to_memory_graph

ingest_text_to_memory_graph("User loves hiking in the Alps and dislikes crowded cities.", source="upload")
```

## Memory schema

Each `Memory` node stores:

| Field | Description |
|---|---|
| `id` | UUID |
| `type` | e.g. `context`, `event`, `fact` |
| `label` | Short title |
| `content` | Chunked text content |
| `source` | e.g. `upload`, `assistant_chat` |
| `created_at` / `last_accessed` | ISO timestamps |
| `stability` | `transient`, `stable`, `permanent` |
| `status` | e.g. `active` |
| `tags` | List of keyword tags |
| `embedding` | 384-dim vector (`all-MiniLM-L6-v2`) |
| `importance` | `very_high`, `high`, `medium`, `low` |

Related entities are linked as separate `Entity` nodes via `(:Memory)-[:RELATED_TO]->(:Entity)`.