# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""Filesystem toolkit for lc."""

import RNS
from pathlib import Path
from typing import Optional

from lc.toolkit import Toolkit, tool

IMAGE_CONVERSION = True

class Filesystem(Toolkit):
    """Toolkit for filesystem operations."""
    
    gate_level = 0
    
    @tool(gate_level=0)
    def read(self, path: str, from_line: int = 1, lines: int = 1000) -> str:
        """
        Read contents of a file.
        
        Args:
            path: Path to the file to read
            from_line: First line to read, 1-indexed (default: 1, the first line)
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
                
                # Clamp invalid values for leniency (read-only operation)
                if from_line < 1: from_line = 1
                if lines    < 1: lines    = 1
                
                if from_line > total:
                    if total == 0: return "File is empty (0 lines)"
                    return f"Error: from_line {from_line} is beyond the end of the file, which has {total} lines"
                
                # Full file fits: return it as-is without summary noise
                if from_line == 1 and lines >= total:
                    return content
                
                selected    = split[from_line-1:from_line-1+lines]
                count       = len(selected)
                end_line    = from_line+count-1
                remaining   = total-end_line
                truncated   = "\n".join(selected)
                continuity  = end_line+1
                
                summary  = f"showing lines {from_line}-{end_line}"
                if remaining > 0: summary += f", {remaining} remaining in file, use from_line={continuity} to continue"
                else:             summary += f", end of file"
                
                return f"{truncated}\n\n ({summary})"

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
                return f"File not found: {path}"
            
            # Check size limit
            limit_mb = 50
            if self.context and self.context.model:
                model_config = self.context.model
                limit_mb = model_config.get("image_size_limit", 50)
            limit_bytes = limit_mb * 1024 * 1024
            file_size = file_path.stat().st_size
            if file_size > limit_bytes:
                return f"Image file exceeds size limit of {limit_mb} MB ({file_size / (1024*1024):.1f} MB)"

            # Detect mime type
            suffix = file_path.suffix.lower()
            mime_types = { '.png':  'image/png',
                           '.jpg':  'image/jpeg',
                           '.jpeg': 'image/jpeg',
                           '.bmp':  'image/bmp',
                           '.gif':  'image/gif',
                           '.webp': 'image/webp',
                           '.avif': 'image/avif' }

            mime_type = mime_types.get(suffix, None)
            if not mime_type: return f"Image type is not supported"

            convert_suffixes = {'.gif', '.webp', '.avif'}
            if IMAGE_CONVERSION and suffix in convert_suffixes:
                converted = self._convert_image(file_path)
                if converted is not None:
                    image_data = converted
                    mime_type = 'image/png'
                else: image_data = file_path.read_bytes()
            else: image_data = file_path.read_bytes()
            
            # Check size limit of resulting data
            if len(image_data) > limit_bytes:
                return f"Image file exceeds size limit of {limit_mb} MB ({len(image_data) / (1024*1024):.1f} MB)"
            
            # Encode
            encoded = base64.b64encode(image_data).decode('utf-8')
            
            return f"data:{mime_type};base64,{encoded}"
            
        except Exception as e: return f"Error reading image: {e}"
    
    @tool(gate_level=0, modality="image")
    def view_pdf(self, path: str, page: int = 1, density: int = 175) -> str:
        """
        View a page of a PDF file in vision modality.
        
        Args:
            path: Path to the PDF file
            page: Page number to view, 1-indexed (default: 1)
            density: Render resolution in DPI (default: 175, range 50-300; use higher values for fine text)
        
        Returns:
            The rendered page image in vision modality for direct viewing, or error message
        """
        
        import base64
        import os
        import re
        import shutil
        import subprocess
        import tempfile
        
        try:
            file_path = Path(path).expanduser()
            
            if not file_path.exists():  return f"File not found: {path}"
            if not file_path.is_file(): return f"Not a file: {path}"
            
            suffix = file_path.suffix.lower()
            if suffix != '.pdf': return f"File is not a PDF: {path}"
            
            if page < 1: return f"Error: Page number must be 1 or greater (got {page}), pages are 1-indexed"
            
            # Clamp density to a sane range; rendered size scales ~quadratically with density
            density = max(50, min(density, 300))
            
            # Locate renderer: prefer ImageMagick 7 "magick", fall back to "convert" (ImageMagick 6)
            render_cmd = self._find_renderer()
            if not render_cmd:
                return ("Error: PDF rendering requires ImageMagick, which was not found. "
                        "Install it with e.g. 'sudo apt install imagemagick' (Debian/Ubuntu), "
                        "'brew install imagemagick' (macOS), or your system package manager.")
            
            # Ghostscript is ImageMagick's delegate for PDF rendering
            if not shutil.which("gs"):
                return ("Error: PDF rendering requires Ghostscript (ImageMagick's PDF delegate), "
                        "which was not found. Install it with e.g. 'sudo apt install ghostscript' "
                        "(Debian/Ubuntu), 'brew install ghostscript' (macOS), or your system package manager.")
            
            # Check size limit for the rendered output
            limit_mb = 50
            if self.context and self.context.model:
                model_config = self.context.model
                limit_mb = model_config.get("image_size_limit", 50)
            limit_bytes = limit_mb * 1024 * 1024
            
            tmp_path = None
            try:
                fd, tmp_path_str = tempfile.mkstemp(suffix=".png")
                os.close(fd)
                tmp_path = Path(tmp_path_str)
                
                # Render the requested page. ImageMagick page indices are
                # 0-based, so convert from the 1-indexed page parameter.
                # The trailing [page] selector is appended unescaped; ImageMagick
                # resolves the final bracket group as the page selector and
                # handles brackets within the filename itself correctly.
                page_index = page - 1
                render_target = f"{file_path}[{page_index}]"
                
                result = subprocess.run([render_cmd, "-density", str(density),
                                         render_target,
                                         "-background", "white",
                                         "-alpha", "remove", "-alpha", "off",
                                         str(tmp_path)],
                                        capture_output=True, text=True, timeout=60)
                
                if result.returncode != 0:
                    stderr = result.stderr or ""
                    # Ghostscript errors carry the page count, e.g.:
                    # "Requested FirstPage is greater than the number of pages in the file: 267"
                    match = re.search(r"number of pages in the file:\s*(\d+)", stderr)
                    if match:
                        total_pages = int(match.group(1))
                        return f"Error: Page {page} is out of range, the PDF has {total_pages} pages"
                    return f"Error rendering PDF page {page}: {stderr.strip() or 'unknown render error'}"
                
                rendered_size = tmp_path.stat().st_size
                if rendered_size > limit_bytes:
                    return (f"Error: Rendered PDF page exceeds size limit of {limit_mb} MB "
                            f"({rendered_size / (1024*1024):.1f} MB). Try a lower density.")
                
                # Read and encode
                image_data = tmp_path.read_bytes()
                encoded = base64.b64encode(image_data).decode('utf-8')
                
                return f"data:image/png;base64,{encoded}"
            
            finally:
                if tmp_path: tmp_path.unlink(missing_ok=True)
        
        except subprocess.TimeoutExpired: return f"Error: PDF page rendering timed out after 60 seconds"
        except Exception as e: return f"Error rendering PDF: {e}"
    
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
            if not file_path.exists(): return f"File not found: {path}"
            
            # Check size limit
            limit_mb = 50
            if self.context and self.context.model:
                model_config = self.context.model
                limit_mb = model_config.get("video_size_limit", 50)
            limit_bytes = limit_mb * 1024 * 1024
            file_size = file_path.stat().st_size
            if file_size > limit_bytes:
                return f"Video file exceeds size limit of {limit_mb} MB ({file_size / (1024*1024):.1f} MB)"
            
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

            mime_type = mime_types.get(suffix, None)
            if not mime_type: return f"Video type is not supported"
            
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
            mime_types = { '.mp3':  'audio/mpeg',
                           '.wav':  'audio/wav',
                           '.flac': 'audio/flac',
                           '.ogg':  'audio/ogg',
                           '.opus': 'audio/opus',
                           '.m4a':  'audio/mp4',
                           '.aac':  'audio/aac',
                           '.wma':  'audio/x-ms-wma' }

            file_path = Path(path).expanduser()
            suffix    = file_path.suffix.lower()
            read_path = file_path
            tmp_path  = None

            if not file_path.exists(): return f"File not found: {path}"

            mime_type = mime_types.get(suffix, None)
            if not mime_type: return f"Audio type is not supported"

            # Check size limit
            limit_mb = 50
            if self.context and self.context.model:
                model_config = self.context.model
                limit_mb = model_config.get("audio_size_limit", 50)
            limit_bytes = limit_mb * 1024 * 1024
            file_size = file_path.stat().st_size
            if file_size > limit_bytes:
                return f"Audio file exceeds size limit of {limit_mb} MB ({file_size / (1024*1024):.1f} MB)"
            
            # If not MP3, try to transcode to MP3 with ffmpeg
            if suffix != '.mp3':
                if shutil.which("ffmpeg"):
                    try:
                        fd, tmp_path_str = tempfile.mkstemp(suffix=".mp3")
                        os.close(fd)
                        tmp_path = Path(tmp_path_str)
                        result = subprocess.run(["ffmpeg", "-y", "-i", str(file_path), "-ar", "16000", "-ac", "1", "-b:a", "32k", str(tmp_path)],
                                                capture_output=True, text=True)
                        if result.returncode == 0:
                            read_path = tmp_path
                            suffix    = ".mp3"
                            mime_type = 'audio/mpeg'

                        else:
                            # Transcoding failed, fall back to original
                            tmp_path.unlink(missing_ok=True)
                            tmp_path = None
                    except Exception as e:
                        # Any error during conversion, fall back to original
                        if tmp_path:
                            tmp_path.unlink(missing_ok=True)
                            tmp_path = None

            # Read and encode
            audio_data = read_path.read_bytes()
            encoded = base64.b64encode(audio_data).decode('utf-8')
            
            # Clean up temp file if we created one
            if tmp_path: tmp_path.unlink(missing_ok=True)
            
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
    
    @tool(gate_level=1)
    def edit_lines(self, path: str, from_line: int, to_line: int, new_content: str) -> str:
        """
        Edit a file by replacing a range of lines with new content.
        
        Args:
            path: Path to the file
            from_line: First line to replace, 1-indexed (first line is 1). May be one past the last line to append new content at the end of the file.
            to_line: Last line to replace, 1-indexed and inclusive. May exceed the number of lines in the file to replace through the end.
            new_content: Replacement text inserted in place of the replaced lines. An empty string deletes the lines.
        
        Returns:
            Success message with the new line count, or error message
        """
        
        try:
            file_path = Path(path).expanduser()
            if not file_path.exists(): return f"Error: File not found: {path}"
            
            content = file_path.read_text(encoding='utf-8')
            split   = content.splitlines()
            total   = len(split)
            
            if from_line < 1:       return f"Error: from_line must be 1 or greater (got {from_line}), lines are 1-indexed"
            if to_line < from_line: return f"Error: to_line ({to_line}) must be greater than or equal to from_line ({from_line})"
            if from_line > total+1:
                if total == 0: return f"Error: File is empty"
                return f"Error: from_line {from_line} is beyond the end of the file, which has {total} lines"
            
            # Compute the replacement span. to_line is clamped to the end of
            # the file, so overshooting replaces through the last line.
            before = split[:from_line-1]
            if from_line > total:
                # Appending at the end: empty span after the last line
                after = []
            else:
                after = split[min(to_line, total):]
            
            new_lines    = new_content.splitlines() if new_content else []
            result_lines = before + new_lines + after
            result       = "\n".join(result_lines)
            
            # Preserve a trailing newline if the original file had one
            if content.endswith("\n") and result_lines:
                result += "\n"
            
            file_path.write_text(result, encoding='utf-8')
            return f"Successfully edited {path} ({len(result_lines)} lines)"
            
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

    ####################
    # Internal Helpers #
    ####################

    def _find_renderer(self) -> Optional[str]:
        import os
        import shutil
        
        render_cmd = shutil.which("magick")
        if render_cmd: return render_cmd
        
        convert_cmd = shutil.which("convert")
        # On Windows, "convert" resolves to the NTFS converter utility,
        # which is not ImageMagick. Skip it in that case.
        if convert_cmd and not (os.name == "nt" and "System32" in convert_cmd):
            return convert_cmd
        
        return None
    
    def _convert_image(self, file_path: Path) -> Optional[bytes]:
        import os
        import subprocess
        import tempfile
        
        render_cmd = self._find_renderer()
        if not render_cmd: return None
        
        tmp_path = None
        try:
            fd, tmp_path_str = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            tmp_path = Path(tmp_path_str)
            
            # The trailing [0] selects the first frame of multi-frame
            # inputs, and is a no-op for single-frame images.
            result = subprocess.run([render_cmd, f"{file_path}[0]", str(tmp_path)],
                                    capture_output=True, text=True, timeout=60)
            if result.returncode != 0: return None
            
            return tmp_path.read_bytes()
        
        except Exception as e:
            RNS.log(f"Could not convert image {file_path} to PNG: {e}", RNS.LOG_WARNING)
            return None
        
        finally:
            if tmp_path: tmp_path.unlink(missing_ok=True)
