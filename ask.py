from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
)

question = input("שאלה: ")
candidate_answer = input("תשובת מועמד (Enter כדי לדלג): ")

results = db.similarity_search_with_score(question, k=3)

print("\n===== המקטעים שנשלפו =====")
for i, (doc, score) in enumerate(results, start=1):
    print(f"\n--- מקטע {i} | {doc.metadata['source']} | עמוד {doc.metadata['page']} | מרחק: {score:.3f}")
    print(doc.page_content)


context = "\n\n".join(
    f"[מקור: {doc.metadata['source']}, עמוד {doc.metadata['page']}]\n{doc.page_content}"
    for doc, _ in results
)

system_prompt = """אתה עוזר שעונה על שאלות אך ורק על סמך המקטעים שמצורפים בהודעה.
כללים:
1. השתמש רק במידע שמופיע במקטעים. אל תשתמש בידע כללי שלך.
2. אם המידע לא מופיע במקטעים, ענה רק: "המידע לא נמצא במסמכים." בלי לנחש ובלי לציין מקור.
3. אם ענית, ציין בסוף את המקור: שם הקובץ ומספר העמוד.
4. ענה בעברית."""

if candidate_answer:
    task = f"""שאלה: {question}
תשובת מועמד: {candidate_answer}

בדוק את תשובת המועמד מול המקטעים בלבד: האם היא נכונה, שגויה, או לא ניתנת לבדיקה כי המידע חסר?
הסבר בקצרה למה."""
else:
    task = f"שאלה: {question}"

user_prompt = f"""מקטעים:
{context}

{task}"""

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
response = llm.invoke([
    ("system", system_prompt),
    ("human", user_prompt),
])

print("\n===== תשובת המודל =====")
print(response.content)

with open("output.txt", "a", encoding="utf-8") as f:
    f.write(f"שאלה: {question}\nתשובת מועמד: {candidate_answer or '-'}\n")
    for i, (doc, score) in enumerate(results, start=1):
        f.write(f"\nמקטע {i} | {doc.metadata['source']} | עמוד {doc.metadata['page']} | מרחק {score:.3f}\n{doc.page_content}\n")
    f.write(f"\nתשובת המודל:\n{response.content}\n{'=' * 40}\n")
