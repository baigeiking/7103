import sys
import os
from pathlib import Path

# Fix Windows unicode output issues
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# Add project root to sys.path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.utils.llm_utils import get_default_llm_client
from src.config import load_env_config

def test_api():
    print("Loading environment config...")
    # Print raw env vars first
    from dotenv import load_dotenv
    load_dotenv()
    print(f"Raw LLM_PROVIDER env var: {os.getenv('LLM_PROVIDER')}")
    
    config = load_env_config()
    print(f"Config LLM_PROVIDER: {config.get('llm_provider')}")
    print(f"Config OPENROUTER_MODEL: {config.get('openrouter_model')}")
    print(f"Config OPENAI_COMPATIBLE_MODEL: {config.get('openai_compatible_model')}")
    
    # ... rest of the function
    
    # Mask API keys for display
    openrouter_key = config.get('openrouter_api_key')
    print(f"OpenRouter API Key present: {'Yes' if openrouter_key else 'No'}")
    
    print("\nInitializing LLM client...")
    try:
        # 1. Test Configured Client
        client = get_default_llm_client()
        print(f"Testing configured provider: {client.provider}")
        
        print("\nSending test request...")
        prompt = "Hello! Please reply with 'API is working correctly' if you receive this."
        response = client.generate_response(prompt)
        
        print("\nResponse received:")
        print("-" * 50)
        print(response)
        print("-" * 50)

        # 2. If configured is NOT openrouter but OpenRouter key exists, try testing OpenRouter explicitly
        if client.provider != 'openrouter' and openrouter_key:
            print("\n" + "="*50)
            print("Detected OpenRouter configuration but current provider is different.")
            print("Attempting to test OpenRouter connection explicitly...")
            
            from src.utils.llm_utils import get_llm_client
            or_client = get_llm_client("openrouter")
            print(f"Initialized OpenRouter client with model: {or_client.model}")
            
            or_response = or_client.generate_response(prompt)
            print("\nOpenRouter Response:")
            print("-" * 50)
            print(or_response)
            print("-" * 50)
            
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")

if __name__ == "__main__":
    test_api()

