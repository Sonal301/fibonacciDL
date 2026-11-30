"""
Ngrok Streamlit Launcher Script.
Launches the Streamlit Fibonacci LSTM app and opens a public ngrok tunnel,
printing the shareable public URL for presentations and remote viewing.

Usage:
    python run_ngrok.py
    # Or with an authtoken:
    python run_ngrok.py --token YOUR_NGROK_AUTHTOKEN
"""

import os
import sys
import time
import argparse
import subprocess
from pyngrok import ngrok, conf


def parse_args():
    parser = argparse.ArgumentParser(description="Expose Streamlit app via ngrok tunnel")
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Streamlit port (default: 8501)"
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Your ngrok auth token (optional if already configured or saved in NGROK_AUTHTOKEN env var)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    port = args.port
    
    print("=" * 65)
    print("  🌐 Fibonacci LSTM Predictor - Public Ngrok Tunnel Launcher")
    print("=" * 65)
    
    # Check for Auth Token
    token = args.token or os.environ.get("NGROK_AUTHTOKEN")
    
    if not token:
        # Check if an auth token is already stored in ngrok's local config
        try:
            current_config = conf.get_default()
        except Exception:
            current_config = None
            
        print("\n[!] Ngrok requires a free account authtoken to create a public tunnel.")
        print("    If you don't have one, get it free in 1 minute at: https://dashboard.ngrok.com/get-started/your-authtoken\n")
        
        user_token = input("Enter your ngrok auth token (or press Enter if already configured): ").strip()
        if user_token:
            token = user_token

    if token:
        print("[1/3] Setting ngrok authentication token...")
        ngrok.set_auth_token(token)
    else:
        print("[1/3] Using existing configured ngrok credentials...")

    # Start Streamlit in subprocess
    print(f"\n[2/3] Starting Streamlit server on 127.0.0.1:{port}...")
    streamlit_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=true"
    ]
    
    streamlit_process = subprocess.Popen(
        streamlit_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    # Allow Streamlit a few seconds to initialize
    print("      Waiting for Streamlit server to bind...")
    time.sleep(4)
    
    # Establish ngrok tunnel explicitly to IPv4 127.0.0.1 to avoid Windows [::1] IPv6 refusal
    print(f"[3/3] Opening public ngrok tunnel to http://127.0.0.1:{port}...")
    try:
        public_url = ngrok.connect(addr=f"http://127.0.0.1:{port}", proto="http")
        print("\n" + "=" * 65)
        print("  🎉 APP IS NOW LIVE ONLINE!")
        print("=" * 65)
        print(f"  👉 Public URL:      \033[92m{public_url}\033[0m")
        print(f"  👉 Local URL:       http://localhost:{port}")
        print("=" * 65)
        print("\nShare the Public URL with your faculty or open it on your phone/laptop.")
        print("Press Ctrl+C in this terminal to shut down the tunnel and server.\n")
        
        # Keep process alive
        while True:
            time.sleep(1)
            # Check if Streamlit exited unexpectedly
            if streamlit_process.poll() is not None:
                print("\n[!] Streamlit process terminated.")
                break
                
    except KeyboardInterrupt:
        print("\n[!] Shutting down ngrok tunnel and Streamlit server...")
    except Exception as e:
        print(f"\n[X] Error launching ngrok tunnel: {e}")
        print("\nTroubleshooting tips:")
        print("1. Sign up for free at https://ngrok.com")
        print("2. Copy your token from https://dashboard.ngrok.com/get-started/your-authtoken")
        print("3. Run: python run_ngrok.py --token <YOUR_TOKEN>")
    finally:
        try:
            ngrok.disconnect(public_url.public_url if 'public_url' in locals() else None)
            ngrok.kill()
        except Exception:
            pass
        if streamlit_process.poll() is None:
            streamlit_process.terminate()
            streamlit_process.wait()
        print("Server stopped cleanly.")


if __name__ == "__main__":
    main()
