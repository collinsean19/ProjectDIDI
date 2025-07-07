from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Any, Tuple, List, Dict
import math
import sympy
from sympy.abc import x, y, z
from rag import rag_query
import logging

logger = logging.getLogger(__name__)

# ========== Security Configuration ==========
SAFE_FUNCTIONS = {
    'log': math.log,
    'exp': math.exp,
    'sqrt': math.sqrt,
    'pow': math.pow,
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'acos': math.acos,
    'asin': math.asin,
    'atan': math.atan,
    'sec': lambda x: 1/math.cos(x),
    'csc': lambda x: 1/math.sin(x),
    'cot': lambda x: 1/math.tan(x),
    'solve': sympy.solve,
    'Symbol': sympy.Symbol
}

# ========== Data Models ==========
class EvaluationResult(BaseModel):
    result: float
    expression: str
    variables: Dict[str, float] = Field(default_factory=dict)

class RetrievedDocument(BaseModel):
    id: str
    content: str
    score: float

class RetrievalResult(BaseModel):
    content: str
    documents: List[RetrievedDocument]

# ========== Core Services ==========
class ToolsetService:
    def __init__(self):
        self._init_math_environment()
        
    def _init_math_environment(self):
        self.safe_env = {
            '__builtins__': {},
            'math': math,
            'sympy': sympy,
            **SAFE_FUNCTIONS
        }
    @tool
    def skip_tool() -> None:
        """Skips the current tool call if the tools are unrelated to user's query"""
        return

    @tool
    def evaluate_expression(self, expression: str) -> EvaluationResult:
        """Evaluates mathematical expressions safely. Supports:
        - Basic arithmetic operations
        - Trigonometric functions (sin, cos, tan)
        - Exponents/logarithms (exp, log, pow)
        - Algebraic solving of equations
        - Variables x, y, z must be provided in expression
        Example: '2^x + sqrt(y) - sin(z)'"""
        try:
            parsed_expr = sympy.sympify(expression)
            variables = {
                str(s): SAFE_FUNCTIONS[str(s)] 
                for s in parsed_expr.free_symbols
                if str(s) in SAFE_FUNCTIONS
            }
            
            result = eval(
                expression,
                {"__builtins__": None},
                {**self.safe_env, **variables}
            )
            
            return EvaluationResult(
                result=float(result),
                expression=expression,
                variables={k: float(v) for k, v in variables.items()}
            )
        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            raise ValueError(f"Evaluation error: {str(e)}")

    @tool(response_format="content_and_artifact")
    def retrieve_information(self, query: str) -> RetrievalResult:
        """Queries a knowledge base of validated documents, returning:
        - Formatted content with source attribution
        - Full document metadata including confidence scores
        
        Example response format:
        'Source: doc_123\nContent: The capital of France is Paris...'"""
        try:
            docs = rag_query(query)
            validated_docs = [
                RetrievedDocument(
                    id=doc.get("id", "unknown"),
                    content=doc.get("text", ""),
                    score=doc.get("score", 0.0)
                ) for doc in docs
            ]
            
            content = "\n\n".join(
                f"Source: {doc.id}\nContent: {doc.content}"
                for doc in validated_docs
            )
            
            return RetrievalResult(
                content=content,
                documents=validated_docs
            )
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            return RetrievalResult(content="", documents=[])

    def get_tools(self):
        return [self.evaluate_expression, self.retrieve_information, self.skip_tool]