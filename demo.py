import re
import ollama
import pickle

#1. Setup Models
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

#######Loading Dataset##########
dataset = [] #Creates an empty list
with open('ABC_Company_Policy_Demo.txt', 'r', encoding='utf-8') as file:
    raw = file.read()
print(f'Loaded document: {len(raw)} characters')

#Cleaning up before chunking
raw_clean = re.sub(r'^=+\s*$', '', raw, flags=re.MULTILINE) #Removes the ==== separator lines 

raw_clean = re.sub(r'\n{3,}', '\n\n', raw_clean) #Removes 3+ blank line 

raw = raw_clean

#Split on subsection headings
parts = re.split(r'(?=^\d+\.\d+\s+[A-Z])', raw, flags=re.MULTILINE) #sir ke jigges korte hobe

dataset = []
for part in parts:
    part = part.strip()
    if not part:
        continue
    # first line is the heading
    lines = part.split('\n', 1)
    heading = lines[0].strip()
    body = lines[1].strip() if len(lines) > 1 else ""

    dataset.append({
        "heading": heading,
        "text": part,
        "body": body,
    })
print(f'Total chunks: {len(dataset)}')
# for c in dataset[:5]:
#     print(f"    {c['heading']}     ({len(c['text'])}  chars)")

################ Vextor DB Creation #######################
VECTOR_DB = []

def add_chunk_to_database(chunk):
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk["text"])['embeddings'][0]
    VECTOR_DB.append((chunk, embedding))

for chunk in dataset:
    add_chunk_to_database(chunk)
print(f"Stored vectors: {len(VECTOR_DB)}")
print(f"Vector dimension: {len(VECTOR_DB[0][1])}")   # expect 768 for bge-base
print(f"Sample heading: {VECTOR_DB[0][0]['heading']}")

with open("vector-db.pkl", "wb") as f:
    pickle.dump(VECTOR_DB, f)
print("Saved to vector_db.pkl")

################## Cosine SImilarity ########################

def cosine_similarity(a,b):
    dot_product = sum([x*y for x, y in zip(a, b)])
    norm_a = sum([x ** 2 for x in a]) ** 0.5
    norm_b = sum([x ** 2 for x in b]) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

############ Retrieval function ##############################

def retrieve(query, top_n=3):
    if not VECTOR_DB:
        return[]
    
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]

    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))

    similarities.sort(key=lambda x: x[1], reverse=True)
    top_n = min(top_n, len(similarities))
    return similarities[:top_n]

################ Query GEneration #######################

input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)
print('Retrieved knowledge: ')
for chunk, similarity in retrieved_knowledge:
    print(f' - (similarity: {similarity:.2f}) {chunk["heading"]}')

contexts = "\n\n".join(
    f"[{chunk['heading']}]\n{chunk['body'] or chunk['text']}"
    for chunk,similarity in retrieved_knowledge
)

instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Dont't make up any new information:
{contexts}
'''

################### Response Generation ######################

stream = ollama.chat(
    model=LANGUAGE_MODEL,
    messages=[
        {'role': 'system', 'content': instruction_prompt},
        {'role': 'user', 'content': input_query}
    ],
    stream=True,
    options={"temperature": 0.0},
)

print('Chatbot response:')
for part in stream:
    print(part['message']['content'], end='', flush=True)

print()

print("\nSources:")
for chunk, score in retrieved_knowledge:
    print(f"  {chunk['heading']}  (score {score:.2f})")