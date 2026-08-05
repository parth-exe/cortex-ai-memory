from neo4j import GraphDatabase

class MemoryGraph:
    def __init__(self, uri, username, password):
        self.driver = GraphDatabase.driver(uri, auth=(username, password))

    def upsert_memory(self, memory):
        query = """
        MERGE (m:Memory {id: $id})
        SET m += {
            type: $type,
            label: $label,
            content: $content,
            source: $source,
            created_at: datetime($created_at),
            last_accessed: datetime($last_accessed),
            importance: $importance,
            stability: $stability,
            status: $status,
            tags: $tags,
            embedding: $embedding
        }
        WITH m
        UNWIND $related_entities AS entity
        MERGE (e:Entity {name: entity})
        MERGE (m)-[:RELATED_TO]->(e)
        RETURN m.id AS id
        """
        with self.driver.session() as session:
            session.run(query, **memory)

    def close(self):
        self.driver.close()