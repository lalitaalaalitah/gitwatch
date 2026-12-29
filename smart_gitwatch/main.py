import asyncio
import logging
import time
import argparse
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from git import Repo
import litellm

# Configure litellm to be quiet
litellm.suppress_debug_info = True

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("smart_gitwatch")

class GitWatcherHandler(FileSystemEventHandler):
    def __init__(self, loop, event_trigger):
        self.loop = loop
        self.event_trigger = event_trigger

    def on_any_event(self, event):
        # Ignore changes in .git directory
        if ".git" in Path(event.src_path).parts:
            return
        # Signal the asyncio loop that a change occurred
        self.loop.call_soon_threadsafe(self.event_trigger.set)

async def generate_commit_message(diff: str, model: str) -> str:
    prompt = f"""You are an expert developer. Write a concise, conventional Git commit message for the following changes.
Do NOT include any greetings, explanations, or markdown blocks. Output ONLY the raw commit message.

Diff:
{diff}
"""
    try:
        response = await litellm.acompletion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            timeout=30,
        )
        msg = response.choices[0].message.content.strip()
        # Clean up possible markdown backticks
        if msg.startswith("```"):
            msg = msg.split("\n", 1)[-1]
            if msg.endswith("```"):
                msg = msg.rsplit("\n", 1)[0]
        return msg.strip()
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        return f"Auto-commit: {time.strftime('%Y-%m-%d %H:%M:%S')}"

async def watch_loop(repo_path: Path, model: str, debounce: float, is_verbose: bool):
    if not is_verbose:
        logger.setLevel(logging.ERROR)

    repo = Repo(repo_path)
    
    loop = asyncio.get_running_loop()
    change_event = asyncio.Event()
    
    handler = GitWatcherHandler(loop, change_event)
    observer = Observer()
    observer.schedule(handler, str(repo_path), recursive=True)
    observer.start()
    
    if is_verbose:
        logger.info(f"Started watching {repo_path} for changes...")
    
    try:
        while True:
            # Wait for any file change event
            await change_event.wait()
            change_event.clear()
            
            # Debounce: wait for silence (debounce time)
            while True:
                try:
                    # Wait for another event to happen within the debounce period
                    await asyncio.wait_for(change_event.wait(), timeout=debounce)
                    # If it didn't timeout, it means an event happened, clear it and restart the wait
                    change_event.clear()
                except asyncio.TimeoutError:
                    # No new events for 'debounce' seconds, proceed to commit
                    break
            
            # Proceed to commit
            try:
                # Stage all changes
                repo.git.add(all=True)
                
                # Get the staged diff
                diff = repo.git.diff(cached=True)
                
                if not diff.strip():
                    continue
                    
                if is_verbose:
                    logger.info("Changes debounced and staged. Generating commit message...")
                
                # Truncate diff if it's too large for LLM context windows
                max_diff_len = 12000
                if len(diff) > max_diff_len:
                    diff = diff[:max_diff_len] + "\n...[Diff truncated for context limits]..."
                
                # Get the message
                commit_msg = await generate_commit_message(diff, model)
                
                # Commit
                repo.index.commit(commit_msg)
                
                if is_verbose:
                    logger.info(f"Successfully committed: {commit_msg}")
                
            except Exception as e:
                logger.error(f"Error during git operations: {e}")
                
    except asyncio.CancelledError:
        observer.stop()
        observer.join()

def main():
    parser = argparse.ArgumentParser(description="Smart Git Watcher with LLM Commit Messages")
    parser.add_argument("path", nargs="?", default=".", help="Path to the git repository to watch")
    parser.add_argument("--model", default="ollama/llama3", help="LiteLLM model string (default: ollama/llama3)")
    parser.add_argument("--debounce", type=float, default=5.0, help="Seconds to wait after the last change before committing (default: 5.0)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging (defaults to silent)")
    
    args = parser.parse_args()
    
    repo_path = Path(args.path).resolve()
    if not (repo_path / ".git").exists():
        print(f"Error: {repo_path} is not a git repository.")
        return
        
    try:
        asyncio.run(watch_loop(repo_path, args.model, args.debounce, args.verbose))
    except KeyboardInterrupt:
        if args.verbose:
            print("\nShutting down Smart Git Watcher.")

if __name__ == "__main__":
    main()
