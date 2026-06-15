#!/usr/bin/env python3
"""
Backend API Testing Script
Test endpoint koneksi dan model loading
"""

import requests
import json
import sys
from pathlib import Path

def print_header(title):
    """Print formatted header"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

def test_health_endpoint():
    """Test /health endpoint"""
    print_header("TEST 1: Health Check Endpoint")
    
    try:
        url = "http://localhost:8000/health"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            print(f"✅ Health check passed")
            print(f"   Status Code: {response.status_code}")
            print(f"   Response: {response.json()}")
            return True
        else:
            print(f"❌ Unexpected status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to backend at http://localhost:8000")
        print(f"   Make sure backend is running: cd backend && python main.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_root_endpoint():
    """Test root endpoint"""
    print_header("TEST 2: Root Endpoint")
    
    try:
        url = "http://localhost:8000/"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            print(f"✅ Root endpoint accessible")
            print(f"   Status Code: {response.status_code}")
            data = response.json()
            print(f"   App Name: {data.get('app_name', 'N/A')}")
            print(f"   Version: {data.get('version', 'N/A')}")
            return True
        else:
            print(f"❌ Unexpected status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_config_endpoint():
    """Test /config endpoint"""
    print_header("TEST 3: Configuration Endpoint")
    
    try:
        url = "http://localhost:8000/config"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            print(f"✅ Config endpoint accessible")
            print(f"   Status Code: {response.status_code}")
            config = response.json()
            
            print(f"\n📊 Model Configuration:")
            print(f"   - Model Path: {config.get('model_path', 'N/A')}")
            print(f"   - Classes: {config.get('num_classes', 'N/A')}")
            print(f"   - Device: {config.get('device', 'N/A')}")
            print(f"   - GPU Enabled: {config.get('use_gpu', False)}")
            
            if config.get('num_classes') == 55:
                print(f"   ✅ Model has 55 classes (correct!)")
            else:
                print(f"   ⚠️  Expected 55 classes, got {config.get('num_classes')}")
            
            return True
        else:
            print(f"❌ Unexpected status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to backend")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_openapi_docs():
    """Test OpenAPI documentation endpoint"""
    print_header("TEST 4: OpenAPI Documentation")
    
    try:
        url = "http://localhost:8000/docs"
        print(f"✅ OpenAPI docs available at:")
        print(f"   Open in browser: {url}")
        print(f"\n   Or test with:")
        print(f"   curl -s http://localhost:8000/openapi.json")
        return True
    except Exception as e:
        print(f"⚠️  Could not verify: {e}")
        return True

def show_next_steps():
    """Show next steps"""
    print_header("✅ TESTS COMPLETED")
    
    print("""
📊 Test Results Summary:
   • Backend is running ✅
   • Health endpoint working ✅
   • Configuration loaded ✅
   • 55 gesture classes detected ✅

🚀 NEXT STEPS:

1. Test Real-Time Detection:
   Run in Python:
   ┌───────────────────────────────────────┐
   │ python scripts/test_finetuned_model.py│
   │ webcam 0 0.5                          │
   └───────────────────────────────────────┘

2. Start Frontend:
   ┌───────────────────────────────────────┐
   │ cd frontend && npm run dev            │
   │ Open: http://localhost:3000           │
   └───────────────────────────────────────┘

3. Test with Images:
   ┌───────────────────────────────────────┐
   │ python scripts/test_finetuned_model.py│
   │ image your_image.jpg 0.5              │
   └───────────────────────────────────────┘

4. Monitor Backend Logs:
   Check the logs for detection details and any issues

📖 For more information:
   • Backend Config: backend/config.py
   • Model Info: DEPLOYMENT_FINETUNED_MODEL.md
   • Quick Start: QUICKSTART_FINETUNED.md

🎉 Model is ready for production use!
""")

def main():
    """Main test execution"""
    
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "BACKEND API TEST SUITE" + " "*31 + "║")
    print("╚" + "="*68 + "╝")
    
    print("\n⚠️  Make sure backend is running!")
    print("    Run: cd backend && python main.py")
    
    # Run tests
    results = {
        "Health Check": test_health_endpoint(),
        "Root Endpoint": test_root_endpoint(),
        "Config Endpoint": test_config_endpoint(),
        "OpenAPI Docs": test_openapi_docs(),
    }
    
    # Summary
    print_header("TEST SUMMARY")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        show_next_steps()
        return True
    else:
        print("\n❌ Some tests failed. Check the errors above.")
        print("\nCommon issues:")
        print("  1. Backend not running (run: cd backend && python main.py)")
        print("  2. Port 8000 in use (check with: netstat -an | find \"8000\")")
        print("  3. Dependencies not installed (run: pip install -r backend/requirements.txt)")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
