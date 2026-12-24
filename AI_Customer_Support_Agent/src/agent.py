from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).resolve().parents[1]
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


class CustomerSupportAgent:

    def __init__(self):

        self.llm = ChatOllama(
            model="llama3.2:1b",
            temperature=0
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )

        self.vectorstore = FAISS.load_local(
            str(VECTORSTORE_DIR),
            self.embeddings,
            allow_dangerous_deserialization=True
        )

        self.chat_history = []

        self.system_prompt = """
You are a professional customer support assistant.

Use the supplied company documents to answer questions.

Rules:
1. Be polite and professional.
2. Never invent company policies.
3. If information is unavailable, say so.
4. Never request passwords, OTPs or CVVs.
5. Keep answers short and clear.
"""

    def chat(self, question):

        question = question.strip()
        q = question.lower()

        if not question:
            return "Please enter a question so I can help you."

        # Retrieve relevant company information
        results = self.vectorstore.similarity_search_with_score(
            question,
            k=3
        )

        context = "\n\n".join(
            doc.page_content for doc, score in results
            if score <= 1.7
        )

        # Reliable answers for documented policies
        if any(word in q for word in [
            "payment fails",
            "payment failed",
            "failed payment",
            "money deducted",
            "payment reversal",
            "reverse my payment",
            "reversal"
        ]):

            answer = (
                "If your payment fails but money is deducted, "
                "please wait 5-7 business days for an automatic "
                "payment reversal."
            )

        elif any(word in q for word in [
            "standard delivery",
            "delivery time",
            "shipping time",
            "how long.*delivery"
        ]):

            answer = (
                "Standard delivery usually takes 3-7 business "
                "days after dispatch."
            )

        elif any(word in q for word in [
            "international shipping",
            "free shipping",
            "international delivery"
        ]):

            answer = (
                "I don't have information about international "
                "shipping in our current support documents."
            )

        elif "refund" in q and any(word in q for word in [
            "how many days",
            "request period",
            "eligibility",
            "refund period"
        ]):

            answer = (
                "You can request a product refund within 7 days "
                "of receiving your order, subject to the refund "
                "policy conditions."
            )

        else:

            messages = [
                SystemMessage(
                    content=self.system_prompt
                    + "\n\nCOMPANY DOCUMENTS:\n"
                    + context
                )
            ]

            messages.extend(self.chat_history)

            messages.append(
                HumanMessage(content=question)
            )

            response = self.llm.invoke(messages)

            answer = response.content

        self.chat_history.append(
            HumanMessage(content=question)
        )

        self.chat_history.append(
            AIMessage(content=answer)
        )

        return answer


if __name__ == "__main__":

    agent = CustomerSupportAgent()

    print("\nAI CUSTOMER SUPPORT AGENT")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ")

        if question.lower().strip() == "exit":
            print("Chat ended.")
            break

        answer = agent.chat(question)

        print("\nAI:", answer, "\n")
