# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""Filesystem toolkit for lc."""

from pathlib import Path
from typing import Optional

from lc.toolkit import Toolkit, tool


class Filesystem(Toolkit):
    """Toolkit for filesystem operations."""
    
    gate_level = 0
    
    @tool(gate_level=0)
    def read(self, path: str, from_line: int = 0, lines: int = 1000) -> str:
        """
        Read contents of a file.
        
        Args:
            path: Path to the file to read
            from_line: Start position of read in lines, defaults to beginning of file
            lines: Maximum number of lines to read
        
        Returns:
            File contents as string, or error message
        """
        
        try:
            file_path = Path(path).expanduser()
            
            if not file_path.exists():  return f"Error: File not found: {path}"
            if not file_path.is_file(): return f"Error: Not a file: {path}"
            
            # Read as text
            try:
                content = file_path.read_text(encoding='utf-8')
                split   = content.splitlines()
                total   = len(split)
                
                if total      <= lines: return content
                else:
                    selected   = split[from_line:from_line+lines]
                    count      = len(selected)
                    remaining  = total-(from_line+count)
                    truncated  = "\n".join(selected)
                    continuity = from_line+lines
                    return f"{truncated}\n\n (showing {count} lines, {remaining} remaining in file, use from_line={continuity} to continue)"

            except UnicodeDecodeError:
                # Try as binary with limited output
                content = file_path.read_bytes()[:2048]
                return f"[Binary file, first 2048 bytes]: {content.hex()}"
                
        except Exception as e:
            return f"Error reading file: {e}"
    
    @tool(gate_level=0, modality="image")
    def view_image(self, path: str) -> str:
        """
        View a file in vision modality.
        
        Args:
            path: Path to the image file
        
        Returns:
            The image data in vision modality for direct viewing
        """
        
        import base64
        
        try:
            file_path = Path(path).expanduser()
            
            if not file_path.exists():
                return f"Error: File not found: {path}"
            
            # Detect mime type
            suffix = file_path.suffix.lower()
            mime_types = { '.png': 'image/png',
                           '.jpg': 'image/jpeg',
                           '.jpeg': 'image/jpeg',
                           '.gif': 'image/gif',
                           '.webp': 'image/webp' }

            mime_type = mime_types.get(suffix, 'image/png')
            
            # Read and encode
            image_data = file_path.read_bytes()
            encoded = base64.b64encode(image_data).decode('utf-8')
            
            return f"data:{mime_type};base64,{encoded}"
            
        except Exception as e: return f"Error reading image: {e}"
    
    @tool(gate_level=0, modality="video")
    def view_video(self, path: str) -> str:
        """
        View a video file in video modality.
        
        Args:
            path: Path to the video file
        
        Returns:
            The video data in video modality for direct viewing
        """
        
        import base64
        
        try:
            file_path = Path(path).expanduser()
            
            if not file_path.exists():
                return f"Error: File not found: {path}"
            
            # Check size limit
            limit_mb = 50
            if self.context and self.context.model:
                model_config = self.context.model
                limit_mb = model_config.get("video_size_limit", 50)
            limit_bytes = limit_mb * 1024 * 1024
            file_size = file_path.stat().st_size
            if file_size > limit_bytes:
                return f"Error: Video file exceeds size limit of {limit_mb} MB ({file_size / (1024*1024):.1f} MB)"
            
            # Detect mime type
            suffix = file_path.suffix.lower()
            mime_types = { '.mp4': 'video/mp4',
                           '.webm': 'video/webm',
                           '.mov': 'video/quicktime',
                           '.avi': 'video/x-msvideo',
                           '.mkv': 'video/x-matroska',
                           '.m4v': 'video/mp4',
                           '.mpeg': 'video/mpeg',
                           '.mpg': 'video/mpeg' }

            mime_type = mime_types.get(suffix, 'video/mp4')
            
            # Read and encode
            video_data = file_path.read_bytes()
            encoded = base64.b64encode(video_data).decode('utf-8')
            
            return f"data:{mime_type};base64,{encoded}"
            
        except Exception as e: return f"Error reading video: {e}"
    
    @tool(gate_level=0, modality="audio")
    def listen_audio(self, path: str) -> str:
        """
        Listen to an audio file in audio modality.
        
        Args:
            path: Path to the audio file
        
        Returns:
            The audio data in audio modality for direct listening
        """
        
        import os
        import base64
        import shutil
        import subprocess
        import tempfile
        
        try:
            file_path = Path(path).expanduser()
            
            if not file_path.exists():
                return f"Error: File not found: {path}"
            
            # Check size limit
            limit_mb = 50
            if self.context and self.context.model:
                model_config = self.context.model
                limit_mb = model_config.get("audio_size_limit", 50)
            limit_bytes = limit_mb * 1024 * 1024
            file_size = file_path.stat().st_size
            if file_size > limit_bytes:
                return f"Error: Audio file exceeds size limit of {limit_mb} MB ({file_size / (1024*1024):.1f} MB)"
            
            suffix = file_path.suffix.lower()
            read_path = file_path
            mime_type = 'audio/mpeg'
            tmp_path = None
            
            # If not MP3, try to transcode to MP3 with ffmpeg
            if suffix != '.mp3':
                if shutil.which("ffmpeg"):
                    try:
                        fd, tmp_path_str = tempfile.mkstemp(suffix=".mp3")
                        os.close(fd)
                        tmp_path = Path(tmp_path_str)
                        result = subprocess.run(["ffmpeg", "-y", "-i", str(file_path), "-ar", "16000", "-ac", "1", "-b:a", "32k", str(tmp_path)],
                                                capture_output=True, text=True)
                        if result.returncode == 0: read_path = tmp_path
                        else:
                            # Transcoding failed, fall back to original
                            tmp_path.unlink(missing_ok=True)
                            tmp_path = None
                    except Exception as e:
                        # Any error during conversion, fall back to original
                        if tmp_path:
                            tmp_path.unlink(missing_ok=True)
                            tmp_path = None
            
            # If we didn't convert (or conversion failed), detect original mime type
            if read_path == file_path:
                mime_types = { '.mp3': 'audio/mpeg',
                               '.wav': 'audio/wav',
                               '.flac': 'audio/flac',
                               '.ogg': 'audio/ogg',
                               '.opus': 'audio/opus',
                               '.m4a': 'audio/mp4',
                               '.aac': 'audio/aac',
                               '.wma': 'audio/x-ms-wma' }
                mime_type = mime_types.get(suffix, 'audio/mpeg')
            
            # Read and encode
            audio_data = read_path.read_bytes()
            encoded = base64.b64encode(audio_data).decode('utf-8')
            
            # Clean up temp file if we created one
            if tmp_path:
                tmp_path.unlink(missing_ok=True)
            
            return f"data:{mime_type};base64,{encoded}"
            
        except Exception as e: return f"Error reading audio: {e}"
    
    @tool(gate_level=1)
    def write(self, path: str, content: str, allow_overwrite: bool = False) -> str:
        """
        Write content to a file. 
        
        Args:
            path: Path to write to
            content: Content to write
            allow_overwrite: Whether overwriting existing files with new content is allowed
        
        Returns:
            Success message or error
        """
        
        try:
            file_path = Path(path).expanduser()
            if file_path.exists() and not allow_overwrite: return f"Error: File already exists, and allow_overwrite was not enabled"

            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding='utf-8')
            
            return f"Successfully wrote {len(content)} characters to {path}"
            
        except Exception as e: return f"Error writing file: {e}"
    
    @tool(gate_level=1)
    def edit(self, path: str, old_string: str, new_string: str) -> str:
        """
        Edit a file by replacing a specific string.
        
        Args:
            path: Path to the file
            old_string: String to find and replace
            new_string: Replacement string
        
        Returns:
            Success message or error
        """
        
        try:
            file_path = Path(path).expanduser()
            if not file_path.exists(): return f"Error: File not found: {path}"
            
            content = file_path.read_text(encoding='utf-8')
            if old_string not in content: return f"Error: String not found in file"
            
            new_content = content.replace(old_string, new_string, 1)
            file_path.write_text(new_content, encoding='utf-8')
            
            return f"Successfully edited {path}"
            
        except Exception as e: return f"Error editing file: {e}"
    
    @tool(gate_level=0)
    def list_dir(self, path: str) -> str:
        """
        List contents of a directory.
        
        Args:
            path: Directory path (use "." for current directory)
        
        Returns:
            Directory listing
        """

        try:
            if not path or path == "": path = "."
            dir_path = Path(path).expanduser()
            
            if not dir_path.exists(): return f"Error: Directory not found: {path}"
            if not dir_path.is_dir(): return f"Error: Not a directory: {path}"
            
            entries = []
            for entry in sorted(dir_path.iterdir()):
                prefix = "📁 " if entry.is_dir() else "📄 "
                entries.append(f"{prefix}{entry.name}")
            
            return "\n".join(entries) if entries else "Empty directory"
            
        except Exception as e: return f"Error listing directory: {e}"
