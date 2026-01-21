import os
import google.genai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Collect all available API keys
api_keys = []
for i in range(1, 10):  # Check for GEMINI_API_KEY, GEMINI_API_KEY_2, etc.
    key_name = f"GEMINI_API_KEY" if i == 1 else f"GEMINI_API_KEY_{i}"
    key_value = os.getenv(key_name)
    if key_value:
        api_keys.append((key_name, key_value))

print(f"Found {len(api_keys)} API key(s) to test...")

# Test each API key individually
for key_name, api_key in api_keys:
    print(f"\nTesting {key_name}...")
    try:
        # Test the API key with a simple request
        test_client = genai.Client(api_key=api_key)
        response = test_client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents="Say 'API is working' in 5 words or less."
        )
        print(f"✅ {key_name} is working! Response: {response.text}")
    except Exception as e:
        error_str = str(e)
        if "429" in error_str and "RESOURCE_EXHAUSTED" in error_str:
            print(f"❌ {key_name} has quota exhausted")
        else:
            print(f"❌ {key_name} failed: {error_str[:100]}...")
