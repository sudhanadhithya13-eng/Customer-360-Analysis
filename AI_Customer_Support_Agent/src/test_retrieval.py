from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).resolve().parents[1]
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

vectorstore = FAISS.load_local(
    str(VECTORSTORE_DIR),
    embeddings,
    allow_dangerous_deserialization=True
)

questions = [
    "What happens if my payment fails?",
    "How long does an automatic payment reversal take?",
    "Do you provide free international shipping?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("=" * 60)

    results = vectorstore.similarity_search_with_score(
        question,
        k=4
    )

    for document, score in results:

        print("\nDistance:", round(float(score), 4))
        print("Source:", document.metadata.get("source"))
        print("Content:", document.page_content)
