import os
import json
import time
import logging
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaEvaluator:
    def __init__(self, model_name="llama3.2:latest", ollama_url="http://localhost:11434"):
        self.model_name = model_name
        self.ollama_url = ollama_url
        
        # Rate limiting (Ollama is local, so we can be more generous)
        self.requests_per_minute = 120
        self.requests_made = []
    
    def wait_if_needed(self):
        """Rate limiting - wait if we've made too many requests"""
        now = datetime.now()
        
        # Remove requests older than 1 minute
        self.requests_made = [req_time for req_time in self.requests_made 
                             if now - req_time < timedelta(minutes=1)]
        
        # If we're at the limit, wait
        if len(self.requests_made) >= self.requests_per_minute:
            oldest_request = min(self.requests_made)
            wait_time = 60 - (now - oldest_request).total_seconds()
            if wait_time > 0:
                logger.info(f"Rate limit reached. Waiting {wait_time:.1f} seconds...")
                time.sleep(wait_time + 1)
                self.requests_made = []
    
    def call_ollama(self, prompt):
        """Make a call to Ollama API"""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": 10,  # Limit output tokens
                    }
                },
                timeout=30
            )
            response.raise_for_status()
            return response.json()["response"]
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama request failed: {e}")
            raise
    
    def evaluate(self, cleaned: str, expected: str) -> float:
        """Evaluate using Ollama"""
        self.wait_if_needed()
        
        # Simple, focused prompt
        prompt = f"""Compare these two email texts and rate their similarity from 0 to 1.
Return ONLY a number between 0 and 1 (like 0.8 or 0.95).

Text A: {cleaned[:400]}
Text B: {expected[:400]}

Similarity score:"""
        
        try:
            self.requests_made.append(datetime.now())
            
            response_text = self.call_ollama(prompt)
            logger.debug(f"Ollama response: '{response_text}'")
            
            # Extract score
            import re
            numbers = re.findall(r'0?\.\d+|[01]', response_text.strip())
            if numbers:
                score = float(numbers[0])
                return min(1.0, max(0.0, score))
            
            logger.warning(f"No valid score found in response: '{response_text}'")
            return 0.5
            
        except Exception as e:
            logger.error(f"Ollama evaluation failed: {e}")
            # Fallback to string similarity
            import difflib
            return difflib.SequenceMatcher(None, cleaned.strip(), expected.strip()).ratio()

def test_ollama_connection(model_name="llama3.2:latest", ollama_url="http://localhost:11434"):
    """Test if Ollama API is working properly"""
    try:
        print("🧪 Testing Ollama API connection...")
        
        response = requests.post(
            f"{ollama_url}/api/generate",
            json={
                "model": model_name,
                "prompt": "Hello, respond with just the word 'working'",
                "stream": False,
                "options": {"temperature": 0, "num_predict": 5}
            },
            timeout=10
        )
        response.raise_for_status()
        
        result = response.json()["response"].strip()
        print(f"✅ Ollama API working! Response: '{result}'")
        return True
        
    except requests.exceptions.ConnectionError:
        print(f"❌ Ollama connection failed: Is Ollama running on {ollama_url}?")
        print("   Try: ollama serve")
        return False
    except requests.exceptions.Timeout:
        print("❌ Ollama request timed out")
        return False
    except Exception as e:
        print(f"❌ Ollama API failed: {e}")
        return False

def check_ollama_models(ollama_url="http://localhost:11434"):
    """Check available Ollama models"""
    try:
        response = requests.get(f"{ollama_url}/api/tags", timeout=5)
        response.raise_for_status()
        models = response.json().get("models", [])
        
        print("📋 Available Ollama models:")
        for model in models:
            name = model.get("name", "unknown")
            size = model.get("size", 0)
            size_gb = size / (1024**3) if size else 0
            print(f"  • {name} ({size_gb:.1f} GB)")
        
        return [model.get("name") for model in models]
    except Exception as e:
        print(f"❌ Could not list models: {e}")
        return []

def analyze_differences(cleaned: str, expected: str):
    """Show what's different"""
    differences = []
    
    cleaned_lines = cleaned.strip().split('\n')
    expected_lines = expected.strip().split('\n')
    
    if len(cleaned_lines) != len(expected_lines):
        differences.append(f"Line count: cleaned={len(cleaned_lines)} vs expected={len(expected_lines)}")
    
    for i, (c_line, e_line) in enumerate(zip(cleaned_lines, expected_lines)):
        if c_line.strip() != e_line.strip():
            differences.append(f"Line {i+1}: '{c_line.strip()}' ≠ '{e_line.strip()}'")
    
    return differences

def test_with_ollama(test_file="test_emails.jsonl", max_tests=10, model_name="llama3.2:latest"):
    """Test using Ollama instead of Gemini"""
    
    # Check available models
    available_models = check_ollama_models()
    
    if model_name not in available_models:
        print(f"⚠️  Model '{model_name}' not found in Ollama")
        if available_models:
            print(f"💡 Available models: {', '.join(available_models)}")
            # Use the first available model as fallback
            model_name = available_models[0]
            print(f"🔄 Using '{model_name}' instead")
        else:
            print("🚫 No models available in Ollama")
            return
    
    # Test the connection
    if not test_ollama_connection(model_name):
        print("🚫 Cannot proceed - Ollama API not working")
        return
    
    print(f"🚀 Testing with Ollama model: {model_name}")
    
    # Import your email cleaner
    try:
        from email_cleaner import EmailCleanerAgent
        agent = EmailCleanerAgent()
    except ImportError:
        print("❌ Could not import EmailCleanerAgent from email_cleaner.py")
        print("💡 Make sure email_cleaner.py exists with EmailCleanerAgent class")
        return
    
    evaluator = OllamaEvaluator(model_name=model_name)
    
    try:
        with open(test_file, "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"❌ Test file '{test_file}' not found")
        return

    total, passed = 0, 0
    results = []
    
    test_lines = lines[:max_tests] if max_tests else lines

    for i, line in enumerate(test_lines, 1):
        try:
            logger.info(f"Processing email {i}/{len(test_lines)}")
            
            data = json.loads(line)
            input_email = data["input"]
            expected_output = data["output"]

            print(f"\n📧 EMAIL {i}:")
            print(f"INPUT: {input_email[:60]}{'...' if len(input_email) > 60 else ''}")

            # Try to clean the email
            logger.info("Cleaning email...")
            try:
                cleaned = agent.clean(input_email)
                print(f"✅ Cleaning successful")
            except Exception as clean_error:
                print(f"❌ Email cleaning failed: {clean_error}")
                # Use input as cleaned for evaluation
                cleaned = input_email
            
            # Small delay between operations
            time.sleep(1)  # Shorter delay for local Ollama
            
            # Evaluate
            logger.info("Evaluating with Ollama...")
            score = evaluator.evaluate(cleaned, expected_output)

            # Analyze differences
            differences = analyze_differences(cleaned, expected_output)
            is_identical = cleaned.strip() == expected_output.strip()
            
            result = {
                "test_id": i,
                "score": score,
                "input": input_email,
                "expected": expected_output,
                "cleaned": cleaned,
                "passed": score >= 0.9,
                "identical": is_identical,
                "differences": differences
            }
            results.append(result)

            print("=" * 60)
            print(f"SCORE: {score:.2f} {'✅ PASS' if score >= 0.9 else '❌ FAIL'}")
            
            if not is_identical:
                print(f"\nEXPECTED: '{expected_output}'")
                print(f"CLEANED:  '{cleaned}'")
                
                if differences:
                    print(f"\nDIFFERENCES ({len(differences)}):")
                    for diff in differences[:2]:
                        print(f"  • {diff}")

            if score >= 0.9:
                passed += 1
            total += 1

            # Shorter delay between tests for local model
            time.sleep(1)
            
        except Exception as e:
            logger.error(f"Failed to process email {i}: {e}")
            total += 1

    # Results
    print(f"\n🎯 FINAL RESULTS:")
    print(f"Passed: {passed}/{total} ({(passed/total)*100:.2f}%)")
    print(f"Model used: {model_name}")
    
    # Save results
    with open("ollama_results.json", "w") as f:
        json.dump({
            "summary": {
                "evaluator": f"ollama-{model_name}",
                "total": total,
                "passed": passed,
                "pass_rate": (passed/total)*100 if total > 0 else 0,
                "timestamp": datetime.now().isoformat()
            },
            "results": results
        }, f, indent=2)

if __name__ == "__main__":
    print("🔧 Using Ollama API for evaluation")
    
    # Check if requests is available
    try:
        import requests
        print("✅ requests package found")
    except ImportError:
        print("❌ Need to install: pip install requests")
        exit(1)
    
    # You can change the model name here if you have others installed
    test_with_ollama(max_tests=5, model_name="llama3.2:latest")