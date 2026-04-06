import requests
import json
import time

API_BASE = "http://127.0.0.1:8001"

def test_query(question: str):
    """Test a query and display the result."""
    print(f"\n{'='*70}")
    print(f"Query: {question}")
    print(f"{'='*70}\n")
    
    try:
        response = requests.post(
            f"{API_BASE}/query",
            json={"question": question, "top_k": 4},
            timeout=90
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ ANSWER:\n{data['answer']}\n")
            print(f"✓ Confidence: {data['confidence']:.2%}")
        else:
            print(f"✗ Error {response.status_code}: {response.text}")
    except Exception as e:
        print(f"✗ Exception: {e}")

if __name__ == "__main__":
    # Test queries
    test_query("How does irrigation affect agricultural yield?")
    test_query("How can I improve soil health in agriculture?")
    test_query("What irrigation methods are best for vegetables?")
