"""Shared, dependency-free chat formatting for inference and RLVR examples."""


def chat_sections(exchanges, question):
    context = "\n\n".join(f"Question: {past}\nAnswer: {answer}" for past, answer in exchanges)
    instruction = (
        "You are a friendly, helpful assistant. Answer each part of the user's question clearly.\n\n"
        f"{question}"
    )
    return context, instruction


def format_prompt(messages):
    exchanges = ((q, a) for (_, q), (_, a) in zip(messages[:-1:2], messages[1::2]))
    context, instruction = chat_sections(exchanges, messages[-1][1])
    prefix = f"### Context\n{context}\n\n" if context else ""
    return f"{prefix}### Instruction\n{instruction}\n\n### Response\n"
