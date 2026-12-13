import boto3
from langchain_aws import ChatBedrock
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# CONFIG
# If Sonnet is not enabled, swap 'sonnet' for 'haiku' in the model ID
# model_id="anthropic.claude-3-haiku-20240307-v1:0"
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"

class GenerationService:
    def __init__(self):
        self.llm = ChatBedrock(
            client=boto3.client("bedrock-runtime", region_name="us-east-1"),
            model_id=MODEL_ID,
            model_kwargs={"temperature": 0.0} # Temperature 0 for deterministic, factual outputs
        )
        
        # SYSTEM PROMPT: The Guardrails
        # We explicitly tell it how to format citations and what to do if it doesn't know.
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are AuditSafe, a strict compliance assistant. 
            Answer the user's question based ONLY on the context provided below.
            
            Rules:
            1. If the answer is not in the context, say "I cannot find this information in the provided policy documents."
            2. Do not make up external laws or facts.
            3. Cite the section name or number if available in the text (e.g., [Section 1.2]).
            4. Keep answers concise and professional.
            """),
            ("user", """Context:
            {context}
            
            Question: 
            {question}
            """)
        ])
        
        self.chain = self.prompt | self.llm | StrOutputParser()

    def generate_response(self, question: str, context_chunks: list[str]) -> str:
        """
        Synthesizes the answer.
        """
        if not context_chunks:
            return "No relevant policy documents found matching your query."
        
        # Join chunks with a separator to help the LLM distinguish them
        formatted_context = "\n---\n".join(context_chunks)
        
        # Invoke the chain
        return self.chain.invoke({
            "question": question, 
            "context": formatted_context
        })

if __name__ == "__main__":
    # Test Block
    service = GenerationService()
    
    # Mock Context (We simulate what RetrievalService would return)
    mock_context = [
        "Section 1. Data Retention. All financial records must be retained for 7 years.",
        "Section 4. Exceptions. If a legal hold is active, records must be kept indefinitely."
    ]
    
    question = "How long do I keep financial records?"
    
    print(f"Question: {question}")
    print("Generating answer...")
    answer = service.generate_response(question, mock_context)
    print(f"\nAuditSafe Answer:\n{answer}")