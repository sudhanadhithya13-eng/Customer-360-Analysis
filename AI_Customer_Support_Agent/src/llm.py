from langchain_ollama import ChatOllama


def get_llm():
    """Connect to the local Llama model."""

    llm = ChatOllama(
        model="llama3.2:1b",
        temperature=0.3
    )

    return llm


if __name__ == "__main__":
    llm = get_llm()

    response = llm.invoke(
        "Explain the role of a customer support agent in two sentences."
    )

    print("\nAI Response:")
    print(response.content)
