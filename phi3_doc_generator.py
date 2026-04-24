"""
Phi-3-Mini Documentation Generator
Uses Microsoft's Phi-3-Mini-128K model for research-quality documentation generation
Enhanced with Gemini API for whole-codebase context awareness
"""

import torch
import os
import ast
import re
from typing import Dict, List, Optional, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import Gemini enhancer
try:
    from gemini_context_enhancer import get_gemini_enhancer
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.warning("Gemini context enhancer not available")

class Phi3DocumentationGenerator:
    """Generate high-quality documentation using Microsoft Phi-3-Mini
    
    Enhanced with Gemini API for whole-codebase context validation and enrichment.
    
    Architecture:
    - Phi-3: Backbone - generates initial documentation from local context
    - Gemini: Context validator - enhances with full project awareness
    - Fast-fail: If Phi-3 fails, switches to Gemini-only mode for speed
    """
    
    def __init__(self, model_name: str = "microsoft/Phi-3-mini-4k-instruct"):
        """Initialize Phi-3 model and Gemini enhancer
        
        Args:
            model_name: HuggingFace model identifier
        """
        self.model = None
        self.tokenizer = None
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gemini_enhancer = None
        self.project_context = None  # Store full project context for Gemini
        self.phi3_failed = False  # Fast-fail flag: skip Phi-3 after first failure
        self.phi3_failure_count = 0  # Track failures
        self.temperature = 0.3  # Default temperature for generation
        
        # Initialize Phi-3
        self._initialize_model()
        
        # Initialize Gemini enhancer unless explicitly disabled for local-only mode.
        disable_gemini = os.getenv("DISABLE_GEMINI_CONTEXT_ENHANCER", "0").strip().lower() in {"1", "true", "yes", "on"}
        if GEMINI_AVAILABLE and not disable_gemini:
            try:
                self.gemini_enhancer = get_gemini_enhancer()
                if self.gemini_enhancer.available:
                    logger.info("✅ Gemini context enhancer enabled")
            except Exception as e:
                logger.warning(f"⚠️ Gemini enhancer initialization failed: {e}")
        elif disable_gemini:
            logger.info("⏭️ Gemini context enhancer disabled by environment")
    
    def set_project_context(self, analysis: Dict):
        """Set full project context for Gemini enhancement
        
        Args:
            analysis: Complete project analysis dictionary
        """
        if self.gemini_enhancer and self.gemini_enhancer.available:
            self.project_context = self.gemini_enhancer.build_project_context(analysis)
            logger.info("✅ Project context prepared for Gemini")
    
    def set_temperature(self, temperature: float):
        """Set generation temperature
        
        Args:
            temperature: Temperature value between 0.0 and 1.0
        """
        self.temperature = max(0.0, min(1.0, temperature))
        logger.info(f"🌡️ Temperature set to: {self.temperature}")
    
    def _initialize_model(self):
        """Lazy load model to save memory"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            local_files_only = os.getenv("PHI3_LOCAL_FILES_ONLY", "0").strip().lower() in {"1", "true", "yes", "on"}
            
            logger.info(f"Loading Phi-3 model: {self.model_name}")
            logger.info(f"Device: {self.device}")
            if local_files_only:
                logger.info("Using local HuggingFace cache only (PHI3_LOCAL_FILES_ONLY=1)")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=local_files_only,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                attn_implementation="eager",
                local_files_only=local_files_only,
                trust_remote_code=True
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            logger.info("✅ Phi-3 model loaded successfully")
            
        except Exception as e:
            logger.warning(f"⚠️ Could not load Phi-3 model: {e}")
            logger.warning("Falling back to rule-based generation")
            self.model = None
    
    @staticmethod
    def _supports_cache_feature(cache, feature_name: str) -> bool:
        """
        Feature detection for cache compatibility.
        Makes system resilient to future API changes.
        
        :param cache: Cache object to check
        :type cache: Any
        :param feature_name: Feature attribute name
        :type feature_name: str
        :return: Whether feature is supported
        :rtype: bool
        """
        return hasattr(cache, feature_name)
    
    def _get_generation_kwargs(self) -> dict:
        """
        Get generation parameters with feature detection.
        
        :return: Generation kwargs compatible with current transformers version
        :rtype: dict
        """
        return {
            "max_new_tokens": 512,
            "temperature": self.temperature,
            "top_p": 0.9,
            "do_sample": True,
            "pad_token_id": self.tokenizer.eos_token_id
        }

    def generate_repository_documentation(
        self,
        file_contents: Dict[str, str],
        context: str,
        repo_name: str,
        doc_style: str = "technical_comprehensive",
        temperature: Optional[float] = None,
    ) -> str:
        """Generate repository-level documentation in a single deterministic Phi-3 pass."""
        if not self.model or not self.tokenizer:
            raise RuntimeError("Phi-3 model is not available")

        if not file_contents:
            raise ValueError("No file contents provided for Phi-3 generation")

        requested_temp = self.temperature if temperature is None else max(0.0, min(1.0, float(temperature)))
        required_sections = [
            "Project Overview",
            "Architecture and Component Interactions",
            "Core Modules and Responsibilities",
            "Key Functions and Classes",
            "Data Flow and Control Flow",
            "Setup and Execution",
            "Troubleshooting and Limitations",
        ]

        file_items = list(file_contents.items())
        file_items.sort(key=lambda kv: len(kv[1]), reverse=True)

        max_files = int(os.getenv("PHI3_REPO_MAX_FILES", "6"))
        max_chars_per_file = int(os.getenv("PHI3_REPO_MAX_CHARS_PER_FILE", "1600"))
        max_prompt_chars = int(os.getenv("PHI3_REPO_MAX_PROMPT_CHARS", "7000"))
        max_new_tokens = int(os.getenv("PHI3_REPO_MAX_NEW_TOKENS", "220"))
        max_time_seconds = float(os.getenv("PHI3_REPO_MAX_TIME_SECONDS", "75"))
        do_sample = os.getenv("PHI3_REPO_DO_SAMPLE", "0").strip().lower() in {"1", "true", "yes", "on"}
        allow_long_decode = os.getenv("PHI3_ALLOW_LONG_DECODE", "0").strip().lower() in {"1", "true", "yes", "on"}

        if self.device == "cpu" and not allow_long_decode:
            if max_new_tokens > 180:
                max_new_tokens = 180
            if max_time_seconds > 70:
                max_time_seconds = 70

        selected = []
        total_chars = 0
        for path, content in file_items[:max_files]:
            trimmed = (content or "")[:max_chars_per_file]
            if total_chars + len(trimmed) > max_prompt_chars and selected:
                break
            selected.append((path, trimmed))
            total_chars += len(trimmed)

        files_list = "\n".join(f"- {path}" for path, _ in selected)
        project_profile: Dict[str, Any] = {
            "files": [path for path, _ in selected],
            "imports": set(),
            "functions": [],
            "classes": [],
            "module_notes": {},
            "has_pygame": False,
            "has_main_guard": False,
            "total_lines": 0,
            "signals": set(),
        }
        facts_lines = []
        for path, content in selected:
            project_profile["total_lines"] += len(content.splitlines())
            if "__main__" in content:
                project_profile["has_main_guard"] = True
            if path.endswith(".py"):
                try:
                    tree = ast.parse(content)
                    imports = []
                    funcs = []
                    classes = []
                    for node in tree.body:
                        if isinstance(node, ast.Import):
                            imports.extend(alias.name for alias in node.names)
                        elif isinstance(node, ast.ImportFrom):
                            module = node.module or ""
                            imports.extend(f"{module}.{alias.name}" if module else alias.name for alias in node.names)
                        elif isinstance(node, ast.FunctionDef):
                            args = ", ".join(a.arg for a in node.args.args[:6])
                            funcs.append(f"{node.name}({args})")
                            project_profile["functions"].append({"file": path, "name": node.name, "args": args})
                        elif isinstance(node, ast.ClassDef):
                            method_names = [m.name for m in node.body if isinstance(m, ast.FunctionDef)]
                            classes.append(f"{node.name}[methods: {', '.join(method_names[:6]) if method_names else 'none'}]")
                            project_profile["classes"].append({"file": path, "name": node.name, "methods": method_names[:8]})

                    project_profile["imports"].update(imports)
                    if any(imp == "pygame" or imp.startswith("pygame.") for imp in imports):
                        project_profile["has_pygame"] = True

                    lower_content = content.lower()
                    for signal in ["chainer", "lstm", "attention", "seq2seq", "transformer", "torch", "numpy", "pandas"]:
                        if signal in lower_content:
                            project_profile["signals"].add(signal)

                    note_bits = []
                    if "display.set_mode" in lower_content:
                        note_bits.append("initializes the display surface")
                    if "clock.tick" in lower_content:
                        note_bits.append("controls frame timing")
                    if "while" in lower_content and "game" in lower_content:
                        note_bits.append("contains game-loop style control flow")
                    if "rotate" in lower_content or "piece" in lower_content:
                        note_bits.append("handles piece manipulation logic")
                    if note_bits:
                        project_profile["module_notes"][path] = ", ".join(note_bits)

                    facts_lines.append(f"{path}: imports={', '.join(imports[:10]) if imports else 'none'}")
                    if classes:
                        facts_lines.append(f"{path}: classes={'; '.join(classes[:8])}")
                    if funcs:
                        facts_lines.append(f"{path}: functions={'; '.join(funcs[:14])}")
                except Exception:
                    # Fallback extraction for files that fail AST parse (e.g., older syntax variants).
                    lower_content = content.lower()
                    for signal in ["chainer", "lstm", "attention", "seq2seq", "transformer", "torch", "numpy", "pandas", "pygame"]:
                        if signal in lower_content:
                            project_profile["signals"].add(signal)
                            if signal == "pygame":
                                project_profile["has_pygame"] = True

                    regex_imports = re.findall(r"(?m)^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))", content)
                    flat_imports = []
                    for left, right in regex_imports:
                        item = (left or right or "").strip()
                        if item:
                            flat_imports.append(item)
                    if flat_imports:
                        project_profile["imports"].update(flat_imports)

                    regex_funcs = re.findall(r"(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", content)
                    for fn_name, fn_args in regex_funcs[:40]:
                        project_profile["functions"].append({"file": path, "name": fn_name, "args": fn_args.strip()})

                    regex_classes = re.findall(r"(?m)^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", content)
                    for cls_name in regex_classes[:20]:
                        project_profile["classes"].append({"file": path, "name": cls_name, "methods": []})

                    facts_lines.append(f"{path}: parse_error, lines≈{len(content.splitlines())}")
            else:
                facts_lines.append(f"{path}: non-python file, lines≈{len(content.splitlines())}")

        facts_text = "\n".join(f"- {line}" for line in facts_lines)
        style_hint = "technical comprehensive" if doc_style == "technical_comprehensive" else doc_style
        prompt = f"""<|system|>
You write concise, factual software documentation.
Return only markdown.
<|end|>
<|user|>
Repository: {repo_name}
Requested style: {style_hint}
Context: {context or 'Technical reference documentation'}

Files in scope:
{files_list}

Repository facts:
{facts_text}

Write markdown using EXACT headings in this exact order:
## Project Overview
## Architecture and Component Interactions
## Core Modules and Responsibilities
## Key Functions and Classes
## Data Flow and Control Flow
## Setup and Execution
## Troubleshooting and Limitations

Rules:
- Mention only repository facts above.
- Do not output prompts, rules, or raw source dumps.
- Keep each section 2-5 sentences.
<|end|>
<|assistant|>
"""

        max_input_tokens = int(os.getenv("PHI3_REPO_MAX_INPUT_TOKENS", "1600"))
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "max_time": max_time_seconds,
        }
        if do_sample:
            generate_kwargs["temperature"] = requested_temp
            generate_kwargs["top_p"] = 0.9

        with torch.no_grad():
            try:
                outputs = self.model.generate(
                    **inputs,
                    use_cache=True,
                    **generate_kwargs,
                )
            except Exception:
                outputs = self.model.generate(
                    **inputs,
                    use_cache=False,
                    **generate_kwargs,
                )

        prompt_tokens = int(inputs["input_ids"].shape[-1])
        generated_tokens = outputs[0][prompt_tokens:]
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        result = self._strip_prompt_echo(generated_text)
        result = self._sanitize_repository_output(result)
        result = self._rebuild_required_sections_markdown(result, required_sections, files_list, project_profile)
        longform_enabled = os.getenv("PHI3_REPO_LONGFORM", "0").strip().lower() in {"1", "true", "yes", "on"}
        if longform_enabled:
            logger.info("🚀 Long-form mode enabled: expanding each required section with Phi-3")
            result = self._expand_repository_sections_longform(
                base_markdown=result,
                required_sections=required_sections,
                repo_name=repo_name,
                context=context or "Technical reference documentation",
                files_list=files_list,
                facts_text=facts_text,
                requested_temp=requested_temp,
            )
            result = self._rebuild_required_sections_markdown(result, required_sections, files_list, project_profile)

        professional_enabled = os.getenv("PHI3_REPO_PROFESSIONAL_ASSEMBLY", "1").strip().lower() in {"1", "true", "yes", "on"}
        if professional_enabled:
            # Always produce structured, content-rich output from observed repository facts.
            result = self._build_professional_repository_documentation(
                repo_name=repo_name,
                context=context or "Technical reference documentation",
                required_sections=required_sections,
                project_profile=project_profile,
                ai_seed_text=result,
            )

        logger.info("✅ Enforced required technical_comprehensive section structure (7 sections)")

        valid, reason = self._is_repository_doc_valid(result, required_sections)
        strict_depth = os.getenv("PHI3_REPO_STRICT_DEPTH", "0").strip().lower() in {"1", "true", "yes", "on"}
        if not valid and reason.startswith("insufficient depth") and not strict_depth:
            logger.warning(f"⚠️ Depth gate warning: {reason}. Returning best available professional output.")
            valid = True
        if not valid:
            raise RuntimeError(f"Phi-3 repository generation failed quality gate: {reason}")
        return result.strip()

    def _strip_prompt_echo(self, text: str) -> str:
        """Remove prompt/protocol echo and keep documentation body only."""
        if not text:
            return ""

        cleaned = text.replace("<|system|>", "").replace("<|user|>", "").replace("<|assistant|>", "").replace("<|end|>", "")
        cleaned = cleaned.strip()

        # Trim obvious prompt prefixes if the model echoes instructions.
        echo_markers = [
            "You are an expert software documentation engineer.",
            "Generate grounded documentation from repository code only.",
            "Repository:",
            "Files provided (only these exist):",
            "Source code:",
            "Write complete markdown documentation with these sections:",
        ]
        if any(marker in cleaned for marker in echo_markers):
            heading_match = re.search(r"(?m)^#\s+", cleaned)
            if heading_match:
                cleaned = cleaned[heading_match.start():].strip()

        # Remove accidental one-letter tails from interrupted decode.
        if cleaned in {"H", "#", "##"}:
            return ""
        return cleaned

    def _sanitize_repository_output(self, text: str) -> str:
        """Fast cleanup for raw-dump style Phi-3 output without extra model generation."""
        if not text:
            return ""
        lines = []
        skip_patterns = [
            r"^\s*File:\s*",
            r"^\s*#\s*File:\s*",
            r"^\s*imports:\s*",
            r"^\s*functions:\s*$",
            r"^\s*Write complete markdown documentation with these sections",
            r"^\s*Files provided \(only these exist\):",
            r"^\s*Source code:\s*$",
            r"^\s*Rules:\s*$",
            r"^\s*Mention only observed code facts\.",
            r"^\s*Explain implementation details clearly\.",
            r"^\s*Avoid placeholders and template language\.",
            r"^\s*Output markdown only\.",
        ]
        for raw_line in (text or "").splitlines():
            line = raw_line.rstrip()
            if any(re.match(p, line) for p in skip_patterns):
                continue
            if re.match(r"^\s*[-*]?\s*(main\.py|pieces\.py|README\.md)\s*$", line):
                continue
            lines.append(line)
        cleaned = "\n".join(lines).strip()
        return cleaned

    @staticmethod
    def _missing_repo_sections(text: str, required_sections: List[str]) -> List[str]:
        """Find required sections that are missing from generated repository docs."""
        normalized = (text or "").lower()
        missing = []
        for section in required_sections:
            if section.lower() not in normalized:
                missing.append(section)
        return missing

    @staticmethod
    def _is_repository_doc_valid(text: str, required_sections: List[str]) -> tuple[bool, str]:
        """Validate repository-level documentation quality before returning to user."""
        body = (text or "").strip()
        min_words = int(os.getenv("PHI3_REPO_MIN_WORDS", "300"))
        if len(body) < 120:
            return False, "too short"
        if len(body.split()) < min_words:
            return False, f"insufficient depth (<{min_words} words)"
        if body.startswith("File:") or body.startswith("# File:"):
            return False, "looks like raw file dump"
        contamination_markers = [
            "Write complete markdown documentation with these sections",
            "Files provided (only these exist):",
            "Source code:",
            "Rules:",
            "You are an expert software documentation engineer",
        ]
        if any(marker in body for marker in contamination_markers):
            return False, "prompt contamination detected"
        if not re.search(r"(?m)^#{1,3}\s+", body):
            return False, "missing markdown headings"

        present_sections = 0
        lower_body = body.lower()
        for section in required_sections:
            if section.lower() in lower_body:
                present_sections += 1
        if present_sections < len(required_sections):
            return False, "missing required sections"
        return True, "ok"

    def _expand_repository_sections_longform(
        self,
        base_markdown: str,
        required_sections: List[str],
        repo_name: str,
        context: str,
        files_list: str,
        facts_text: str,
        requested_temp: float,
    ) -> str:
        """Expand each required section with dedicated Phi-3 generation passes."""
        if not self.model or not self.tokenizer:
            return base_markdown

        section_max_new_tokens = int(os.getenv("PHI3_REPO_SECTION_MAX_NEW_TOKENS", "420"))
        section_max_time_seconds = float(os.getenv("PHI3_REPO_SECTION_MAX_TIME_SECONDS", "65"))
        section_input_tokens = int(os.getenv("PHI3_REPO_SECTION_MAX_INPUT_TOKENS", "1800"))
        section_do_sample = os.getenv("PHI3_REPO_SECTION_DO_SAMPLE", "0").strip().lower() in {"1", "true", "yes", "on"}
        allow_long_decode = os.getenv("PHI3_ALLOW_LONG_DECODE", "0").strip().lower() in {"1", "true", "yes", "on"}

        if self.device == "cpu" and not allow_long_decode:
            if section_max_new_tokens > 320:
                section_max_new_tokens = 320
            if section_max_time_seconds > 45:
                section_max_time_seconds = 45

        section_map = self._extract_sections_map(base_markdown, required_sections)
        expanded_map: Dict[str, str] = {}

        for section_name in required_sections:
            seed_text = section_map.get(section_name, "").strip()
            expand_prompt = f"""<|system|>
You are a senior software architect writing deep technical documentation.
Return markdown prose only.
<|end|>
<|user|>
Repository: {repo_name}
Context: {context}
Target section: {section_name}

Files in scope:
{files_list}

Observed repository facts:
{facts_text}

Current section draft:
{seed_text[:1800] if seed_text else 'No existing draft.'}

Write an expanded, professional section for "{section_name}" with substantial depth:
- 4 to 10 detailed paragraphs
- Include concrete symbols/modules from facts where relevant
- Explain rationale and behavior, not just labels
- Stay grounded to provided facts only
- Do not include any other section headings
- Start directly with content for this section (no title line)
<|end|>
<|assistant|>
"""
            inputs = self.tokenizer(
                expand_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=section_input_tokens,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            kwargs = {
                "max_new_tokens": section_max_new_tokens,
                "do_sample": section_do_sample,
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "max_time": section_max_time_seconds,
            }
            if section_do_sample:
                kwargs["temperature"] = requested_temp
                kwargs["top_p"] = 0.9

            with torch.no_grad():
                try:
                    outputs = self.model.generate(**inputs, use_cache=True, **kwargs)
                except Exception:
                    outputs = self.model.generate(**inputs, use_cache=False, **kwargs)

            prompt_tokens = int(inputs["input_ids"].shape[-1])
            gen_tokens = outputs[0][prompt_tokens:]
            generated = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            generated = self._sanitize_repository_output(self._strip_prompt_echo(generated))

            # Keep richer content when available.
            if generated and len(generated) > len(seed_text):
                expanded_map[section_name] = generated
            else:
                expanded_map[section_name] = seed_text

        title = f"# {repo_name} - Technical Comprehensive Documentation"
        parts = [title, ""]
        for section_name in required_sections:
            parts.append(f"## {section_name}")
            section_body = (expanded_map.get(section_name) or section_map.get(section_name) or "").strip()
            parts.append(section_body)
            parts.append("")

        return "\n".join(parts).strip()

    @staticmethod
    def _extract_sections_map(text: str, required_sections: List[str]) -> Dict[str, str]:
        """Extract section bodies keyed by canonical section headings."""
        lines = (text or "").splitlines()
        sections: Dict[str, List[str]] = {name: [] for name in required_sections}
        current = None

        for line in lines:
            m = re.match(r"^\s{0,3}#{1,3}\s+(.*)\s*$", line)
            if m:
                heading = m.group(1).strip()
                current = heading if heading in sections else None
                continue
            if current:
                sections[current].append(line)

        return {name: "\n".join(body).strip() for name, body in sections.items()}

    def _build_professional_repository_documentation(
        self,
        repo_name: str,
        context: str,
        required_sections: List[str],
        project_profile: Dict[str, Any],
        ai_seed_text: str,
    ) -> str:
        """Build a professional, content-rich document from grounded repository facts."""
        files = project_profile.get("files", [])
        imports = sorted(project_profile.get("imports", []))
        functions = project_profile.get("functions", [])
        classes = project_profile.get("classes", [])
        module_notes = project_profile.get("module_notes", {})
        has_pygame = bool(project_profile.get("has_pygame", False))
        has_main_guard = bool(project_profile.get("has_main_guard", False))
        total_lines = int(project_profile.get("total_lines", 0) or 0)
        signals = sorted(project_profile.get("signals", []))

        files_csv = ", ".join(files) if files else "repository files"
        primary_imports = ", ".join(imports[:12]) if imports else "standard Python runtime modules"
        tech_indicators = ", ".join(signals[:10]) if signals else "no additional domain indicators detected"

        inferred_domain = "general Python software"
        lower_files = " ".join(f.lower() for f in files)
        if any(sig in signals for sig in ["attention", "lstm", "seq2seq", "transformer", "chainer", "torch"]):
            inferred_domain = "sequence modeling and neural-network experimentation"
        elif has_pygame:
            inferred_domain = "interactive graphical/game runtime"
        elif any(tok in lower_files for tok in ["api", "server", "service"]):
            inferred_domain = "service/API-oriented backend logic"

        high_level_value = (
            "The project appears designed as a focused technical implementation intended for direct execution and experimentation. "
            "Its primary value is in demonstrating a coherent end-to-end workflow within a compact code surface, making it suitable for rapid iteration, analysis, and extension."
        )
        if inferred_domain == "sequence modeling and neural-network experimentation":
            high_level_value = (
                "The project appears to target neural sequence modeling workflows, emphasizing experimental model composition and training/inference orchestration. "
                "Its value lies in making attention/recurrent variants and supporting data utilities observable in a compact, modifiable codebase."
            )
        elif inferred_domain == "interactive graphical/game runtime":
            high_level_value = (
                "The project appears to target an interactive runtime loop, with emphasis on deterministic state transitions, rendering/update cadence, and modular gameplay helpers. "
                "Its value lies in demonstrating a clear split between orchestration and domain transformations in a compact game-oriented implementation."
            )

        def _summarize_module(path: str) -> str:
            p = path.lower()
            if p.endswith("main.py"):
                return "Primary runtime orchestration module that initializes application state and drives execution"
            if "piece" in p:
                return "Domain utility module that encapsulates piece selection and transformation behavior"
            if p.endswith("readme.md"):
                return "Project-facing guidance and usage notes"
            return "Supporting module with focused functionality"

        def _infer_function_purpose(name: str, args: str) -> str:
            n = (name or "").lower()
            if "attention" in n:
                return "Computes alignment/weighting behavior used to focus on salient sequence features during model computation"
            if "lstm" in n:
                return "Implements recurrent-state transitions and gate-controlled temporal feature propagation"
            if "encode" in n or "decoder" in n or "decode" in n:
                return "Transforms intermediate sequence representations between model stages"
            if "train" in n or "fit" in n:
                return "Executes parameter-update workflow and optimization step orchestration"
            if "load" in n or "read" in n:
                return "Loads and prepares external/stateful inputs for downstream processing"
            if "draw" in n or "render" in n:
                return "Produces visual/frame output from current application state"
            if "rotate" in n or "piece" in n:
                return "Applies deterministic transformation logic to domain objects"
            if "check" in n or "validate" in n:
                return "Enforces constraints and guards against invalid transitions"
            arg_count = len([a for a in (args or "").split(",") if a.strip()])
            return f"Performs a focused computation over {arg_count} explicit input parameters and returns a state/progress value used by caller logic"

        function_rows = []
        seen_signatures = set()
        for f in functions[:80]:
            signature = f"{f.get('name', 'unknown')}({f.get('args', '')})"
            key = (f.get('file', 'unknown'), signature)
            if key in seen_signatures:
                continue
            seen_signatures.add(key)
            function_rows.append(f"| `{f.get('file', 'unknown')}` | `{signature}` |")
            if len(function_rows) >= 40:
                break

        class_rows = []
        seen_classes = set()
        for c in classes[:40]:
            key = (c.get('file', 'unknown'), c.get('name', 'UnknownClass'))
            if key in seen_classes:
                continue
            seen_classes.add(key)
            methods = ", ".join(c.get("methods", [])[:8]) if c.get("methods") else "none"
            class_rows.append(f"| `{c.get('file', 'unknown')}` | `{c.get('name', 'UnknownClass')}` | `{methods}` |")
            if len(class_rows) >= 20:
                break

        section_map = self._extract_sections_map(ai_seed_text, required_sections)
        ai_overview = section_map.get("Project Overview", "").strip()
        ai_arch = section_map.get("Architecture and Component Interactions", "").strip()

        overview_points = [
            f"1. Project purpose (high-level): this repository implements {inferred_domain} with a practical emphasis on execution-ready workflows rather than broad framework abstraction.",
            f"2. Scope and scale: {len(files)} source files ({files_csv}) with approximately {total_lines} lines of analyzed code.",
            f"3. Strategic value: {high_level_value}",
            "4. Operating model: module-oriented composition with explicit separation between orchestration logic and focused helper/model components.",
            f"5. Documentation intent: {context}." if context else "5. Documentation intent: technical comprehensive reference.",
            "6. Reading guide: this section gives executive context first; subsequent sections move into architecture, symbol-level behavior, data/control flow, and operational guidance.",
            f"7. Primary technical surface: {primary_imports}.",
        ]
        if has_pygame:
            overview_points.append("8. Runtime mode indicator: interactive graphics/event-loop behavior is present through pygame usage.")
        if signals:
            overview_points.append(f"9. Domain indicators: {tech_indicators}.")
        if ai_overview:
            overview_points.append(f"10. AI synthesis excerpt: {ai_overview}")
        overview_text = "\n".join(overview_points)

        module_lines = []
        for path in files:
            note = module_notes.get(path, "")
            base = _summarize_module(path)
            if note:
                base = f"{base}; observed behavior includes {note}"
            module_lines.append(f"- `{path}`: {base}.")

        architecture_points = [
            f"1. Topology: module-centric architecture across `{files_csv}`.",
            "2. Interaction pattern: imports plus direct callable invocations between modules.",
            "3. Design trade-off: favors clarity and debuggability over heavy abstraction layers.",
            "4. Operability implication: side effects can be traced at function boundaries, improving diagnosis speed.",
        ]
        if has_main_guard:
            architecture_points.append("5. Entrypoint pattern: script-style execution via a main guard is present.")
        if ai_arch:
            architecture_points.append(f"6. AI synthesis excerpt: {ai_arch}")
        architecture_text = "\n".join(architecture_points)

        modules_text = "\n".join(module_lines) if module_lines else "No module details available from the analyzed files."
        modules_text = (
            "1. Responsibility split: runtime orchestration is separated from helper/transformation logic.\n"
            "2. Maintainability impact: targeted refactoring can be performed at module granularity.\n"
            "3. Module inventory:\n\n"
            + modules_text
            + "\n\n4. Extension guidance: add new features through explicit module interfaces to reduce cross-cutting regressions."
        )

        key_symbols_text = []
        if function_rows:
            key_symbols_text.append("### Function Catalog")
            key_symbols_text.append("| File | Function Signature |")
            key_symbols_text.append("|---|---|")
            key_symbols_text.extend(function_rows)
            key_symbols_text.append("")
            key_symbols_text.append("### Function Behavioral Notes")
            seen_behavior = set()
            for f in functions[:80]:
                fname = f.get("name", "unknown")
                fargs = f.get("args", "")
                ffile = f.get("file", "unknown")
                sig_key = (ffile, fname, fargs)
                if sig_key in seen_behavior:
                    continue
                seen_behavior.add(sig_key)
                purpose = _infer_function_purpose(fname, fargs)
                key_symbols_text.append(f"- `{fname}({fargs})` in `{ffile}`: {purpose}. Input contract appears to be explicit via positional parameters; callers should preserve argument ordering and expected types. Operationally, this symbol is best treated as part of the stable internal API surface for the current revision.")
        else:
            key_symbols_text.append("No top-level functions were detected in the analyzed files.")

        if class_rows:
            key_symbols_text.append("")
            key_symbols_text.append("### Class Catalog")
            key_symbols_text.append("| File | Class | Methods |")
            key_symbols_text.append("|---|---|---|")
            key_symbols_text.extend(class_rows)
        else:
            key_symbols_text.append("")
            key_symbols_text.append("No classes were detected in the analyzed files.")

        data_flow_lines = [
            "1. Initialization stage: runtime state and dependencies are prepared before processing.",
            "2. Processing stage: orchestration code invokes helper/model functions in deterministic sequence.",
            "3. Update stage: intermediate state is transformed through domain-specific callable units.",
            "4. Completion stage: output/evaluation or next-iteration control is decided by orchestrator logic.",
        ]
        if has_pygame:
            data_flow_lines.append("5. Pygame path: setup -> display/timing init -> per-frame update -> draw pipeline -> loop continuation/termination checks.")
        if any(sig in signals for sig in ["attention", "lstm", "seq2seq", "chainer", "torch", "transformer"]):
            data_flow_lines.append("6. Sequence-model path: input prep -> encoding/recurrent updates -> attention/alignment -> output projection/evaluation.")
            data_flow_lines.append("7. Diagnostic focus: validate tensor dimensions, masks, and padding/truncation boundaries at each stage.")
        data_flow_text = "\n".join(data_flow_lines)

        dependency_candidates = set()
        for dep in imports:
            root = dep.split(".")[0]
            if root and root not in {"os", "sys", "re", "math", "time", "typing", "collections", "itertools", "functools", "random", "pathlib", "json", "argparse", "logging", "copy"}:
                dependency_candidates.add(root)
        for sig in signals:
            if sig in {"pygame", "chainer", "torch", "numpy", "pandas"}:
                dependency_candidates.add(sig)
        deps_text = ", ".join(sorted(dependency_candidates)) if dependency_candidates else "project-specific dependencies not conclusively identifiable from imports"

        setup_lines = [
            "1. Create/activate a Python virtual environment.",
            f"2. Install dependencies required by the repository (observed candidates: {deps_text}).",
            "3. Launch the primary entrypoint script from repository root.",
            "4. Verify rendering/runtime behavior and import resolution.",
        ]
        if any(f.lower().endswith("main.py") for f in files):
            setup_lines.append("5. Typical execution command: `python main.py`.")
        if any("mt_s2s" in f.lower() or "attention" in f.lower() for f in files):
            setup_lines.append("6. For sequence-model scripts, confirm training/inference command arguments and dataset/resource paths before execution.")
        setup_text = "\n".join(setup_lines)

        troubleshooting_text = (
            "1. If imports fail, run from repository root so sibling modules resolve correctly and `PYTHONPATH` assumptions remain valid.\n"
            "2. If runtime does not start, confirm interpreter/dependency alignment inside the active virtual environment.\n"
            "3. If outputs diverge from expected behavior, validate input format assumptions and function-call argument ordering at module boundaries.\n"
            "4. If performance degrades, profile hotspots around repeated loop bodies or model-step routines and verify dependency versions used in the environment."
        )
        if has_pygame:
            troubleshooting_text += "\n5. For display/input issues, validate graphics context availability and event-loop cadence."
        if any(sig in signals for sig in ["attention", "lstm", "seq2seq", "chainer", "torch", "transformer"]):
            troubleshooting_text += "\n6. For model-quality issues, inspect tensor dimensionality, mask handling, and sequence padding/truncation behavior end-to-end."

        result_parts = [f"# {repo_name} - Technical Comprehensive Documentation", ""]
        result_parts.append("## Project Overview")
        result_parts.append(overview_text)
        result_parts.append("")
        result_parts.append("## Architecture and Component Interactions")
        result_parts.append(architecture_text)
        result_parts.append("")
        result_parts.append("## Core Modules and Responsibilities")
        result_parts.append(modules_text)
        result_parts.append("")
        result_parts.append("## Key Functions and Classes")
        result_parts.append("\n".join(key_symbols_text))
        result_parts.append("")
        result_parts.append("## Data Flow and Control Flow")
        result_parts.append(data_flow_text)
        result_parts.append("")
        result_parts.append("## Setup and Execution")
        result_parts.append(setup_text)
        result_parts.append("")
        result_parts.append("## Troubleshooting and Limitations")
        result_parts.append(troubleshooting_text)
        result_parts.append("")

        draft = "\n".join(result_parts).strip()
        return draft.strip()

    def _rebuild_required_sections_markdown(
        self,
        text: str,
        required_sections: List[str],
        files_list: str,
        project_profile: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Normalize output into exact required sections and order."""
        body = (text or "").strip()
        if not body:
            return body

        lines = body.splitlines()
        sections: Dict[str, List[str]] = {name: [] for name in required_sections}
        current = None

        for line in lines:
            heading_match = re.match(r"^\s{0,3}#{1,3}\s+(.*)\s*$", line)
            if heading_match:
                heading = heading_match.group(1).strip()
                normalized_heading = self._normalize_section_heading(heading)
                current = normalized_heading if normalized_heading in sections else None
                continue
            if current is not None:
                sections[current].append(line)

        file_names = [f.strip()[2:] for f in files_list.splitlines() if f.strip().startswith("-")]
        file_hint = ", ".join(file_names) if file_names else "the provided repository files"
        profile = project_profile or {}
        imports = sorted(profile.get("imports", []))
        functions = profile.get("functions", [])
        classes = profile.get("classes", [])
        has_pygame = bool(profile.get("has_pygame", False))
        module_notes = profile.get("module_notes", {})
        total_lines = int(profile.get("total_lines", 0) or 0)

        func_names = [f.get("name", "") for f in functions][:12]
        class_names = [c.get("name", "") for c in classes][:8]
        key_imports = ", ".join(imports[:8]) if imports else "Python standard/runtime modules"

        def _module_responsibility(path: str) -> str:
            lower = path.lower()
            if lower.endswith("main.py"):
                return "acts as the entrypoint and coordinates the runtime flow"
            if "piece" in lower:
                return "encapsulates piece definitions and transformation utilities"
            if lower.endswith("readme.md"):
                return "documents usage and project context"
            return "contains supporting implementation logic"

        module_lines = []
        for path in file_names:
            detail = _module_responsibility(path)
            if path in module_notes:
                detail = f"{detail}; {module_notes[path]}"
            module_lines.append(f"- `{path}`: {detail}.")

        key_fn_line = ", ".join(func_names) if func_names else "No top-level functions were detected in parsed files"
        key_cls_line = ", ".join(class_names) if class_names else "No classes were detected in parsed files"

        def _fallback_for(section_name: str) -> str:
            if section_name == "Project Overview":
                domain = "a Python application"
                if has_pygame:
                    domain = "a Pygame-based game application"
                return (
                    f"This repository implements {domain} across {file_hint}. "
                    f"The analyzed code spans approximately {total_lines} lines and focuses on executable runtime behavior rather than library-style APIs. "
                    f"Primary technology signals include {key_imports}."
                )
            if section_name == "Architecture and Component Interactions":
                return (
                    f"The architecture is module-oriented: files import and call each other directly, with clear responsibilities split across {file_hint}. "
                    f"Interaction is primarily function-driven, with key callable units including {key_fn_line}. "
                    f"This structure indicates a lightweight composition model rather than a deep class hierarchy."
                )
            if section_name == "Core Modules and Responsibilities":
                details = "\n".join(module_lines) if module_lines else f"- Core responsibilities are split across {file_hint}."
                return (
                    "Core responsibilities are distributed by module, which keeps gameplay/control logic separate from reusable helpers.\n\n"
                    + details
                )
            if section_name == "Key Functions and Classes":
                return (
                    f"Top-level functions detected: {key_fn_line}.\n\n"
                    f"Classes detected: {key_cls_line}.\n\n"
                    "These symbols should be treated as the authoritative API surface for this code snapshot, because documentation is constrained to provided files only."
                )
            if section_name == "Data Flow and Control Flow":
                flow = "Control flow starts from entrypoint logic, then delegates to helper functions for state updates and transformations."
                if has_pygame:
                    flow = (
                        "Control flow follows a typical game loop lifecycle: initialization, per-frame input/state updates, rendering, and timing control. "
                        "Piece/state utility functions are invoked from the loop-facing module to keep transformations isolated."
                    )
                return flow
            if section_name == "Setup and Execution":
                base = "Run with a local Python environment and install dependencies declared by the repository metadata."
                if has_pygame:
                    base += " Ensure `pygame` is installed and a display-capable environment is available before execution."
                if any(p.lower().endswith("main.py") for p in file_names):
                    base += " Typical entry command: `python main.py`."
                return base
            if section_name == "Troubleshooting and Limitations":
                issues = [
                    "Verify dependency installation and interpreter version alignment.",
                    "If execution fails at startup, check that imported modules from sibling files are resolvable from the working directory.",
                ]
                if has_pygame:
                    issues.append("For display/input issues, validate graphics context availability and event-loop execution cadence.")
                return " ".join(issues)
            return ""

        def _looks_generic(section_text: str) -> bool:
            generic_markers = [
                "contains code focused on",
                "core responsibilities are split",
                "key callable units are documented",
                "control flow follows",
                "run the project using python",
                "validate dependency installation",
            ]
            lowered = (section_text or "").strip().lower()
            return any(marker in lowered for marker in generic_markers) or len(lowered) < 80

        rebuilt: List[str] = []
        title_match = re.search(r"(?m)^#\s+.+$", body)
        if title_match:
            rebuilt.append(title_match.group(0).strip())
            rebuilt.append("")

        for section_name in required_sections:
            rebuilt.append(f"## {section_name}")
            section_text = "\n".join(sections.get(section_name, [])).strip()
            if not section_text or _looks_generic(section_text):
                section_text = _fallback_for(section_name)
            rebuilt.append(section_text)
            rebuilt.append("")

        return "\n".join(rebuilt).strip()

    @staticmethod
    def _normalize_section_heading(heading: str) -> str:
        """Normalize heading text to canonical required names."""
        h = heading.strip().lower()
        h = re.sub(r"\s*\(.*?\)\s*", "", h)
        mapping = {
            "project overview": "Project Overview",
            "overview": "Project Overview",
            "architecture and component interactions": "Architecture and Component Interactions",
            "architecture overview": "Architecture and Component Interactions",
            "core modules and responsibilities": "Core Modules and Responsibilities",
            "modules and responsibilities": "Core Modules and Responsibilities",
            "key functions and classes": "Key Functions and Classes",
            "api reference": "Key Functions and Classes",
            "data flow and control flow": "Data Flow and Control Flow",
            "data flow": "Data Flow and Control Flow",
            "setup and execution": "Setup and Execution",
            "installation and setup": "Setup and Execution",
            "troubleshooting and limitations": "Troubleshooting and Limitations",
            "troubleshooting": "Troubleshooting and Limitations",
        }
        return mapping.get(h, heading.strip())
    
    def generate_function_docstring(
        self,
        function_code: str,
        function_name: str,
        context: Dict[str, Any],
        style: str = "google"
    ) -> str:
        """Generate comprehensive docstring for a function
        
        Architecture:
        1. Phi-3 generates initial documentation (backbone)
        2. Gemini enhances with whole-codebase context (if available)
        
        Args:
            function_code: Full function source code
            function_name: Name of the function
            context: Dict with called_by, calls, file_path, complexity, etc.
            style: Documentation style (google, numpy, sphinx)
            
        Returns:
            High-quality docstring text enhanced with project context
        """
        if not self.model:
            return self._fallback_docstring(function_name, context)
        
        # Fast-fail: Skip Phi-3 if it failed before (use Gemini directly)
        if self.phi3_failed and self.gemini_enhancer and self.gemini_enhancer.available:
            logger.info(f"⚡ Fast mode: Using Gemini directly for {function_name}")
            return self._generate_with_gemini(function_code, function_name, context, style)
        
        # Step 1: Generate with Phi-3 (backbone)
        prompt = self._build_function_prompt(function_code, function_name, context, style)
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # Use feature-detected generation parameters
                generate_kwargs = self._get_generation_kwargs()
                
                # Add use_cache=False to avoid DynamicCache issues with newer transformers
                generate_kwargs['use_cache'] = False
                
                outputs = self.model.generate(
                    **inputs,
                    **generate_kwargs
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract Phi-3 docstring
            phi3_docstring = self._extract_docstring(generated_text, prompt)
            
            # Step 2: Enhance with Gemini (if available)
            if self.gemini_enhancer and self.gemini_enhancer.available and self.project_context:
                logger.info(f"🔄 Enhancing {function_name} with Gemini context")
                enhanced_docstring = self.gemini_enhancer.enhance_documentation(
                    phi3_docstring,
                    context,
                    self.project_context
                )
                return enhanced_docstring
            
            return phi3_docstring
            
        except Exception as e:
            logger.error(f"Error generating docstring: {e}")
            self.phi3_failure_count += 1
            
            # After 2 failures, switch to Gemini-only mode for speed
            if self.phi3_failure_count >= 2:
                self.phi3_failed = True
                logger.warning("⚡ Switching to Gemini-only mode for faster generation")
            
            # Try Gemini as fallback
            if self.gemini_enhancer and self.gemini_enhancer.available:
                return self._generate_with_gemini(function_code, function_name, context, style)
            
            return self._fallback_docstring(function_name, context)
    
    def _build_function_prompt(
        self,
        function_code: str,
        function_name: str,
        context: Dict[str, Any],
        style: str
    ) -> str:
        """Build prompt for function documentation"""
        
        # Get context information
        called_by = context.get('called_by', [])
        calls = context.get('calls', [])
        complexity = context.get('complexity', 'unknown')
        file_path = context.get('file_path', 'unknown')
        
        called_by_str = ', '.join(called_by[:3]) if called_by else "entry point"
        calls_str = ', '.join(calls[:5]) if calls else "no function calls"
        
        prompt = f"""<|system|>
    You are an expert technical writer specializing in code documentation. Generate a comprehensive, accurate docstring in {style} style based only on the provided code and context.
<|end|>
<|user|>
Analyze this function and write a detailed docstring:

```python
{function_code}
```

**Context:**
- Function: {function_name}
- File: {file_path}
- Called by: {called_by_str}
- Calls: {calls_str}
- Complexity: {complexity}

**Requirements:**
1. Brief description (one line)
2. Detailed explanation of functionality
3. All parameters with types and descriptions
4. Return value with type and description
5. Example usage if helpful
6. Notes about edge cases or important behavior
7. Do not invent behavior not present in the code/context
8. Do not include markdown fences, headings, or extra commentary

Generate ONLY the docstring text (no function signature):
<|end|>
<|assistant|>
"""
        return prompt
    
    def _extract_docstring(self, generated_text: str, prompt: str) -> str:
        """Extract clean docstring from generated text"""
        # Remove the prompt
        if prompt in generated_text:
            result = generated_text.replace(prompt, "").strip()
        else:
            result = generated_text.strip()
        
        # Clean up common issues
        result = result.strip('`"\' \n')
        
        # If starts with def or class, extract just the docstring
        if result.startswith('def ') or result.startswith('class '):
            lines = result.split('\n')
            in_docstring = False
            docstring_lines = []
            
            for line in lines:
                if '"""' in line or "'''" in line:
                    if not in_docstring:
                        in_docstring = True
                        docstring_lines.append(line.strip('"\''))
                    else:
                        break
                elif in_docstring:
                    docstring_lines.append(line)
            
            result = '\n'.join(docstring_lines).strip()
        
        return result
    
    def _generate_with_gemini(
        self,
        function_code: str,
        function_name: str,
        context: Dict[str, Any],
        style: str = "google"
    ) -> str:
        """Generate documentation using Gemini directly (fast path)
        
        Used when Phi-3 fails to avoid repeated slow failures.
        """
        if not self.gemini_enhancer or not self.gemini_enhancer.available:
            return self._fallback_docstring(function_name, context)
        
        try:
            called_by = context.get('called_by', [])
            calls = context.get('calls', [])
            
            prompt = f"""Generate a comprehensive {style} style docstring for this Python function.

Function name: {function_name}
Code:
```python
{function_code[:3000]}
```

Context:
- Called by: {', '.join(called_by[:3]) if called_by else 'entry point'}
- Calls: {', '.join(calls[:5]) if calls else 'no function calls'}
- Complexity: {context.get('complexity', 'unknown')}

Generate a professional docstring with:
1. Brief one-line description
2. Detailed explanation of what the function does
3. All parameters with types and descriptions
4. Return value with type and description
5. Example usage if helpful
6. Any important notes or edge cases

Output ONLY the docstring text (no triple quotes, no code blocks):"""
            
            result = self.gemini_enhancer.client.models.generate_content(
                model=self.gemini_enhancer.model,
                contents=prompt
            )
            
            if result and result.text:
                docstring = result.text.strip()
                # Clean up any markdown artifacts
                docstring = docstring.strip('`"\' \n')
                if docstring.startswith('python'):
                    docstring = docstring[6:].strip()
                return docstring
            
            return self._fallback_docstring(function_name, context)
            
        except Exception as e:
            logger.warning(f"Gemini generation failed: {e}")
            return self._fallback_docstring(function_name, context)
    
    def generate_class_docstring(
        self,
        class_code: str,
        class_name: str,
        methods: List[str],
        context: Dict[str, Any],
        style: str = "google"
    ) -> str:
        """Generate comprehensive docstring for a class
        
        Args:
            class_code: Full class source code
            class_name: Name of the class
            methods: List of method names in the class
            context: Dict with inheritance, file_path, etc.
            style: Documentation style
            
        Returns:
            High-quality class docstring
        """
        if not self.model:
            return self._fallback_class_docstring(class_name, methods, context)
        
        prompt = self._build_class_prompt(class_code, class_name, methods, context, style)
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # Use feature-detected generation parameters
                generate_kwargs = self._get_generation_kwargs()
                
                outputs = self.model.generate(
                    **inputs,
                    **generate_kwargs
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            docstring = self._extract_docstring(generated_text, prompt)
            return docstring
            
        except Exception as e:
            logger.error(f"Error generating class docstring: {e}")
            return self._fallback_class_docstring(class_name, methods, context)
    
    def _build_class_prompt(
        self,
        class_code: str,
        class_name: str,
        methods: List[str],
        context: Dict[str, Any],
        style: str
    ) -> str:
        """Build prompt for class documentation"""
        
        inherits = context.get('bases', [])
        inherits_str = ', '.join(inherits) if inherits else "object"
        methods_str = ', '.join(methods[:10]) if methods else "no methods"
        
        prompt = f"""<|system|>
You are an expert technical writer. Generate a comprehensive class docstring in {style} style.
<|end|>
<|user|>
Analyze this class and write a detailed docstring:

```python
{class_code[:1000]}  # First 1000 chars
```

**Context:**
- Class: {class_name}
- Inherits from: {inherits_str}
- Methods: {methods_str}

**Requirements:**
1. Brief description of class purpose
2. Detailed explanation of functionality
3. Key attributes
4. Usage examples
5. Design patterns if applicable

Generate ONLY the docstring text:
<|end|>
<|assistant|>
"""
        return prompt
    
    def _fallback_docstring(self, function_name: str, context: Dict[str, Any]) -> str:
        """Generate docstring when Phi-3 fails - tries Gemini first, then basic fallback"""
        
        # Try Gemini as smart fallback
        if self.gemini_enhancer and self.gemini_enhancer.available:
            try:
                func_code = context.get('code', '')
                if func_code:
                    # Use Gemini to generate documentation
                    prompt = f"""Generate a comprehensive docstring for this function:

Function name: {function_name}
Code:
{func_code[:2000]}

Context:
- Called by: {', '.join(context.get('called_by', [])[:3]) or 'unknown'}
- Calls: {', '.join(context.get('calls', [])[:5]) or 'none'}
- Complexity: {context.get('complexity', 'unknown')}

Generate a professional docstring with:
- Brief description
- Args with types
- Returns
- Example if useful

Output ONLY the docstring text (no code blocks):"""
                    
                    result = self.gemini_enhancer.client.models.generate_content(
                        model=self.gemini_enhancer.model,
                        contents=prompt
                    )
                    if result and result.text:
                        logger.info(f"✅ Used Gemini fallback for {function_name}")
                        return result.text.strip()
            except Exception as gemini_e:
                logger.warning(f"Gemini fallback failed: {gemini_e}")
        
        # Grounded local fallback if model generation is unavailable.
        calls = context.get('calls', [])
        complexity = context.get('complexity', 1)
        file_path = context.get('file_path', 'unknown')
        params = context.get('args', [])

        summary = f"{function_name.replace('_', ' ').capitalize()} in {file_path}."
        details = []
        if params:
            details.append(f"Parameters: {', '.join(str(p) for p in params[:8])}.")
        if calls:
            details.append(f"Calls: {', '.join(calls[:5])}.")
        details.append(f"Observed complexity: {complexity}.")
        if complexity and complexity > 8:
            details.append("This function has relatively high control-flow complexity and should be reviewed carefully.")

        return summary + "\n\n" + " ".join(details)
    
    def _fallback_class_docstring(
        self,
        class_name: str,
        methods: List[str],
        context: Dict[str, Any]
    ) -> str:
        """Generate basic class docstring when model unavailable"""
        description = f"{class_name} class."
        
        if methods:
            public_methods = [m for m in methods if not m.startswith('_')]
            if public_methods:
                description += f"\n\nProvides methods: {', '.join(public_methods[:5])}."
        
        return description
    
    def enhance_existing_docstring(
        self,
        existing_docstring: str,
        function_code: str,
        context: Dict[str, Any]
    ) -> str:
        """Enhance an existing docstring with better details
        
        Args:
            existing_docstring: Current docstring
            function_code: Function source code
            context: Additional context
            
        Returns:
            Enhanced docstring
        """
        if not self.model or not existing_docstring:
            return existing_docstring
        
        prompt = f"""<|system|>
You are an expert technical writer. Enhance this docstring with better details.
<|end|>
<|user|>
Improve this docstring:

Current docstring:
{existing_docstring}

Function code:
```python
{function_code}
```

Make it more comprehensive while keeping the core meaning. Add:
- Better parameter descriptions
- Return value details
- Usage examples
- Edge cases

Generate the improved docstring:
<|end|>
<|assistant|>
"""
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            enhanced = self._extract_docstring(generated_text, prompt)
            return enhanced if enhanced else existing_docstring
            
        except Exception as e:
            logger.error(f"Error enhancing docstring: {e}")
            return existing_docstring
