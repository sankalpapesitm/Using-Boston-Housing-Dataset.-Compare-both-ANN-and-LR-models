#!/usr/bin/env python
"""
Wrapper script to run Boston Housing analysis with proper error handling
"""

import sys
import os
import traceback
import subprocess

def main():
    """Run the analysis script with error handling"""
    try:
        print("Starting Boston Housing Analysis...")
        print(f"Working directory: {os.getcwd()}")
        print(f"Python executable: {sys.executable}")
        
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        print(f"Script directory: {script_dir}")
        
        # Change to script directory to ensure relative paths work
        os.chdir(script_dir)
        print(f"Changed to: {os.getcwd()}")
        
        # Check if housing.csv exists
        if not os.path.exists('housing.csv'):
            raise FileNotFoundError(f"housing.csv not found in {os.getcwd()}")
        
        print("housing.csv found ✓")
        
        # Run the main analysis script
        result = subprocess.run(
            [sys.executable, 'Boston_ANN_vs_LinearRegression_Comparison.py'],
            cwd=script_dir,
            capture_output=False,
            timeout=600  # 10 minute timeout
        )
        
        if result.returncode != 0:
            print(f"\nWarning: Script exited with code {result.returncode}")
            sys.exit(result.returncode)
        
        print("\n✅ Analysis completed successfully!")
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ File Error: {e}")
        print(f"Looking for housing.csv in: {os.getcwd()}")
        print(f"Available files: {os.listdir(os.getcwd())[:10]}")
        return 1
    except subprocess.TimeoutExpired:
        print("\n❌ Analysis took too long (timeout after 10 minutes)")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {type(e).__name__}: {e}")
        print("\nTraceback:")
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    sys.exit(main())
