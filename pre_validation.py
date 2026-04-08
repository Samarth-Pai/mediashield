"""
Pre-submission validation script.
Checks all requirements before final submission.
"""

import subprocess
import sys
import json
from pathlib import Path


def check_file_exists(path: str, name: str) -> bool:
    """Check if a required file exists."""
    if Path(path).exists():
        print(f"✓ {name} exists")
        return True
    else:
        print(f"✗ {name} missing")
        return False


def check_python_syntax(filepath: str) -> bool:
    """Check Python file for syntax errors."""
    try:
        with open(filepath, 'r') as f:
            compile(f.read(), filepath, 'exec')
        print(f"✓ {filepath} has valid Python syntax")
        return True
    except SyntaxError as e:
        print(f"✗ {filepath} has syntax error: {e}")
        return False


def check_imports():
    """Check if all required imports work."""
    try:
        import client
        import environment
        import inference
        import models
        import server.app
        import server.mediashield_environment
        print("✓ All Python modules import successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def check_environment_functionality():
    """Test basic environment functionality."""
    try:
        from environment import MediaShieldEnvironment
        env = MediaShieldEnvironment()
        
        # Test reset
        state = env.reset()
        assert state is not None
        print("✓ Environment reset works")
        
        # Test state
        state = env.state()
        assert state is not None
        print("✓ Environment state retrieval works")
        
        # Test step
        response = env.step("authenticate")
        assert response is not None
        print("✓ Environment step works")
        
        return True
    except Exception as e:
        print(f"✗ Environment functionality error: {e}")
        return False


def check_dockerfile():
    """Check if Dockerfile exists and is valid."""
    if not Path("Dockerfile").exists():
        print("✗ Dockerfile missing")
        return False
    
    try:
        # Try to build image (optional, requires Docker)
        result = subprocess.run(
            ["docker", "build", "-t", "mediashield-test", "."],
            capture_output=True,
            timeout=300
        )
        if result.returncode == 0:
            print("✓ Dockerfile builds successfully")
            return True
        else:
            print(f"⚠ Dockerfile build warning: {result.stderr.decode()[:100]}")
            return False
    except FileNotFoundError:
        print("⚠ Docker not installed; skipping Dockerfile build test")
        return True
    except subprocess.TimeoutExpired:
        print("⚠ Docker build timeout")
        return False


def check_requirements():
    """Check requirements.txt."""
    if not Path("requirements.txt").exists():
        print("✗ requirements.txt missing")
        return False
    
    print("✓ requirements.txt exists")
    return True


def main():
    """Run all validation checks."""
    print("\n" + "="*60)
    print("MediaShield Pre-Submission Validation")
    print("="*60 + "\n")
    
    checks = [
        ("Config Files", [
            ("openenv.yaml", lambda: check_file_exists("openenv.yaml", "openenv.yaml")),
            ("pyproject.toml", lambda: check_file_exists("pyproject.toml", "pyproject.toml")),
            ("README.md", lambda: check_file_exists("README.md", "README.md")),
            ("requirements.txt", lambda: check_requirements()),
            ("Dockerfile", lambda: check_dockerfile()),
            ("__init__.py", lambda: check_file_exists("__init__.py", "__init__.py")),
            ("client.py", lambda: check_file_exists("client.py", "client.py")),
        ]),
        ("Source Code", [
            ("models.py syntax", lambda: check_python_syntax("models.py")),
            ("environment.py syntax", lambda: check_python_syntax("environment.py")),
            ("client.py syntax", lambda: check_python_syntax("client.py")),
            ("inference.py syntax", lambda: check_python_syntax("inference.py")),
            ("server/app.py syntax", lambda: check_python_syntax("server/app.py")),
            ("server/mediashield_environment.py syntax", lambda: check_python_syntax("server/mediashield_environment.py")),
        ]),
        ("Imports", [
            ("Python imports", lambda: check_imports()),
        ]),
        ("Functionality", [
            ("Environment basics", lambda: check_environment_functionality()),
            ("OpenEnv wrapper import", lambda: __import__("server.app")),
        ]),
    ]
    
    results = {}
    total_passed = 0
    total_checks = 0
    
    for category, category_checks in checks:
        print(f"\n{category}:")
        print("-" * 60)
        results[category] = {}
        
        for check_name, check_fn in category_checks:
            try:
                passed = check_fn()
                results[category][check_name] = passed
                if passed:
                    total_passed += 1
                total_checks += 1
            except Exception as e:
                print(f"✗ {check_name}: {e}")
                results[category][check_name] = False
                total_checks += 1
    
    # Print summary
    print("\n" + "="*60)
    print(f"Validation Summary: {total_passed}/{total_checks} checks passed")
    print("="*60)
    
    if total_passed == total_checks:
        print("✓ All checks passed! Ready for submission.")
        return 0
    else:
        print(f"✗ {total_checks - total_passed} checks failed. Please fix issues before submitting.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
