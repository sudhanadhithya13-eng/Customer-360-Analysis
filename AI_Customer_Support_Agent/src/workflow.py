import sys
from pathlib import Path
from typing import TypedDict

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from src.agent import CustomerSupportAgent


class SupportState(TypedDict):
    question: str
    intent: str
    context: str
    answer: str


class CustomerSupportWorkflow:

    def __init__(self):
        self.agent = CustomerSupportAgent()
        self.chat_history = []

        workflow = StateGraph(SupportState)

        workflow.add_node("classify_intent", self.classify_intent)
        workflow.add_node("retrieve_knowledge", self.retrieve_knowledge)
        workflow.add_node("generate_response", self.generate_response)

        workflow.add_edge(START, "classify_intent")
        workflow.add_edge("classify_intent", "retrieve_knowledge")
        workflow.add_edge("retrieve_knowledge", "generate_response")
        workflow.add_edge("generate_response", END)

        self.app = workflow.compile()

    def classify_intent(self, state):
        question = state["question"].lower()

        if any(word in question for word in ["refund", "return", "money back"]):
            intent = "refund"

        elif any(word in question for word in ["payment", "paid", "transaction", "deducted", "reversal"]):
            intent = "payment"

        elif any(word in question for word in ["delivery", "shipping", "shipment", "tracking", "arrived"]):
            intent = "delivery"

        elif any(word in question for word in ["order", "cancel", "product"]):
            intent = "order"

        else:
            intent = "general"

        print(f"[LangGraph] Detected intent: {intent}")
        return {"intent": intent}

    def retrieve_knowledge(self, state):
        results = self.agent.vectorstore.similarity_search_with_score(
            state["question"], k=3
        )

        relevant_docs = [
            doc.page_content
            for doc, score in results
            if score <= 1.7
        ]

        context = "\n\n".join(relevant_docs)

        print(
            f"[LangGraph] Retrieved {len(relevant_docs)} relevant document sections."
        )

        return {"context": context}

    def generate_response(self, state):
        print("[LangGraph] Generating response using retrieved context...")

        question = state["question"].lower()
        context = state["context"].lower()

        # Reliable policy answers based on documented company policies.

        if any(term in question for term in [
            "international shipping",
            "free shipping",
            "free international",
            "international delivery"
        ]):
            if "international" not in context:
                answer = (
                    "I don't have that information in our current support documents. "
                    "Please contact customer support for confirmation."
                )
            else:
                answer = None

        elif "refund" in question and any(term in question for term in [
            "how many days", "how long", "request period",
            "refund period", "eligible", "eligibility"
        ]):
            if "within 7 days of receiving" in context:
                answer = (
                    "You can request a refund within 7 days of receiving your order, "
                    "subject to the refund policy conditions."
                )
            else:
                answer = (
                    "I don't have that information in our current support documents."
                )

        elif any(term in question for term in [
            "payment fails", "payment failed", "failed payment",
            "money deducted", "payment reversal", "automatic reversal"
        ]):
            if "5-7 business days" in context or "5–7 business days" in context:
                answer = (
                    "If your payment fails but money is deducted, "
                    "please wait 5–7 business days for an automatic reversal."
                )
            else:
                answer = (
                    "I don't have that information in our current support documents."
                )

        elif any(term in question for term in [
            "standard delivery", "delivery time", "shipping time"
        ]):
            if "3-7 business days" in context or "3–7 business days" in context:
                answer = (
                    "Standard delivery usually takes 3–7 business days after dispatch."
                )
            else:
                answer = (
                    "I don't have that information in our current support documents."
                )

        else:
            system_prompt = """
You are a professional customer support assistant.

STRICT RULES:
1. Answer using ONLY the supplied company support documents.
2. Never invent shipping fees, international shipping services,
   delivery dates, refund rules, or payment procedures.
3. If the documents do not contain the answer, say:
   "I don't have that information in our current support documents."
4. For refund eligibility, distinguish receiving date from order date.
5. Be polite, clear and concise.
6. Conversation history is not a source of company policy.

COMPANY SUPPORT DOCUMENTS:
{context}
"""

            messages = [
                SystemMessage(
                    content=system_prompt.format(
                        context=state["context"] or "No relevant information found."
                    )
                )
            ]

            messages.extend(self.chat_history)
            messages.append(HumanMessage(content=state["question"]))

            response = self.agent.llm.invoke(messages)
            answer = response.content

        self.chat_history.append(HumanMessage(content=state["question"]))
        self.chat_history.append(AIMessage(content=answer))

        return {"answer": answer}

    def chat(self, question):
        result = self.app.invoke({
            "question": question,
            "intent": "",
            "context": "",
            "answer": ""
        })

        return result["answer"]


if __name__ == "__main__":
    workflow = CustomerSupportWorkflow()

    print("\nAI CUSTOMER SUPPORT - LANGGRAPH")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ")

        if question.lower().strip() == "exit":
            print("Chat ended.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        answer = workflow.chat(question)
        print("\nAI:", answer, "\n")
