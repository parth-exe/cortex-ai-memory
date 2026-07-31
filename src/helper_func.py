import json
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os, re
import datetime
import uuid
import textwrap
from src.memory_graph import MemoryGraph
load_dotenv()

chat_groq = ChatGroq(model="openai/gpt-oss-20b", api_key=os.getenv("GROQ_API_KEY"))


NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def chunk_text(text, max_chars=400):
    chunks = textwrap.wrap(text, width=max_chars, break_long_words=False, replace_whitespace=False)
    return [chunk.strip() for chunk in chunks if chunk.strip()]

def chat_with_assistant(user_input: str, chat_history: list = None, memories: str = None) -> str:
    """
    Chat with the assistant using LangChain Groq chat model.
    """
    messages = []
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": f"Memory Context from Agent: {memories}\n\nUser Input: {user_input}"})

    resp = chat_groq.invoke(messages)
    return resp.content

def generate_memory_ingestion_cypher_query(user_input: str, entities=None) -> str:
    """
    Generates a Neo4J cypher query for memory ingestion based on the user input.
    """
    MEMORY_INGESTOR_PROMPT = f"""You are an intelligent and expert assistant designed to generate Neo4J cypher queries based on user requests regarding memory ingestion. Your job is to decide if the memory is worthy of being stored in the knowledge graph or not.
    If it is worthy of being stored, generate key properties for the cypher query including:
    - type: The type of memory (e.g., "context", "event", "fact", ..... ).
    - label: A concise label for the memory.
    - content: The main content summarised in a few sentences for the memory.
    - stability: The stability of the memory (e.g., "transient", "stable", "permanent").
    - importance: The importance score of the memory (e.g., "very_high", "high", "medium", "low").
    - related entities: A list of related entities (e.g., people, organizations, topics, likes, dislikes, food, travel, hobbies... etc) associated with the memory. Here is a list of entities that exist in this knowledge graph: {entities}. In case it seems important to add any relevant entity, include it in the related entities list. Create new entities if necessary.
    
    Factors to consider when deciding if the memory is worthy of being stored:
    - Update Given by User: Has the user provided new or updated information
    - Novelty: Is the memory novel or does it repeat existing knowledge?
    - Relevance: Is the information relevant to the user's interests or goals?
    - Uniqueness: Does the memory provide new information that is not already stored?
    - Importance: Does the memory contain critical or significant information?
    - Contextual Value: Does the memory add valuable context to existing information?
    - User Statements: Has the user indicated that this information is important to them?
    - Emotional Resonance: Does the memory evoke a strong emotional response or connection for the user?
    - User Preferences: Any personal preferences indicated by the user regarding what they consider important to remember, likings, dislikes, or priorities. This includes any food, travel, hobby, or lifestyle preferences mentioned by the user.
    - User information: Any personal information provided by the user like a plan, meeting details, event details, or any other personal data.
    
    Do not generate random or fabricated information. Base your decision solely on the user input provided.
    Do not ingest questions or requests for information.
    
    
    If the memory is not worthy of being stored, respond with "NO_INGESTION_NEEDED"
    
    Factors for NO_INGESTION_NEEDED:
    - The input is a pure question and has no personal information in it.
    - The input does not provide any new, relevant, or important information.
    - The input is vague or lacks sufficient detail to create a meaningful memory.
    - The input is a duplicate of existing memories.
    - The input is irrelevant to the user's interests or goals.
    - The input is trivial or insignificant.
    - The input does not add any contextual value to existing information.
    - The input does not align with the user's stated preferences or priorities.
 
    DO NOT include any explanations or additional text, only provide the parameters in a JSON or the "NO_INGESTION_NEEDED" response.
    DO NOT ENCAPSULATE THE RESPONSE IN MARKDOWN FORMATTING like ```json ... ```.
    
    Example Response for ingestion needed & include ALL keys:
    {{"type": "event", "label": "Japan Trip", "content": "User plans a trip to Japan next month, focusing on an itinerary for Osaka.", "related_entities": ["Japan", "Osaka", "Travel"], "importance": "high", "stability": "stable" }}
    """
    resp = chat_groq.invoke([MEMORY_INGESTOR_PROMPT + f"\nUser Input: {user_input}"])
    return resp.content

def extract_query_tags(query_text):
    """
    Extract simple lowercase keyword tags from the query for tag boosting.
    """
    words = re.findall(r"\b[a-zA-Z]{3,}\b", query_text.lower())
    stop_words = {"what", "show", "were", "the", "and", "about", "did", "you", "tell", "any", "give", "during", "for"}
    return list(set(w for w in words if w not in stop_words))

def get_all_entities():
    """
    Fetch all entity names from the Neo4j database.
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    query = "MATCH (e:Entity) RETURN e.name AS name"
    with driver.session() as session:
        results = session.run(query)
        entities = [record["name"] for record in results]
    driver.close()
    return entities

def ingest_text_to_memory_graph(
    input_text,
    source="upload",
    tags=None
):
    response = generate_memory_ingestion_cypher_query(input_text, entities=get_all_entities())
    if response.strip() == "NO_INGESTION_NEEDED":
        print("❌ Ingestion not needed based on the input.")
        return
    print("✅ Ingestion parameters generated:", response)

    parsed = json.loads(response)
    print(parsed)
    label = parsed.get("label", "Untitled Document")
    text = parsed.get("content", input_text)
    related_entities = parsed.get("related_entities", [])
    stability = parsed.get("stability", "transient")
    importance = parsed.get("importance", "medium")
  

    if related_entities is None:
        related_entities = []
    if tags is None:
        tags = []

    graph = MemoryGraph(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    chunks = chunk_text(text)
    now = datetime.datetime.utcnow().isoformat() + "Z"

    for i, chunk in enumerate(chunks):
        embedding = embedder.encode(chunk).tolist()
        memory_id = str(uuid.uuid4())
        memory = {
            "id": memory_id,
            "type": parsed.get("type", "context"),
            "label": f"{label}",
            "content": chunk,
            "source": source,
            "created_at": now,
            "last_accessed": now,
            "stability": stability,
            "status": "active",
            "tags": tags,
            "embedding": embedding,
            "related_entities": related_entities,
            "importance": importance,
        }
        graph.upsert_memory(memory)
        print(f"Ingested: {memory['label']} | Importance: {memory['importance']}")
    graph.close()