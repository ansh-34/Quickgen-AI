"""Tokenization Module for T5 Question Generation (Phase 2).

Wraps Hugging Face AutoTokenizer for T5-style sequence-to-sequence models:
- Formats and tokenizes input contexts with question generation task prefix
- Tokenizes target questions
- Applies padding and truncation to configurable maximum lengths
- Generates attention masks
- Prepares labels by masking pad tokens with -100 for CrossEntropyLoss ignore_index
- Decodes generated token sequences back to clean text strings
"""

from typing import Any, Dict, List, Optional, Union
import torch
from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

from src.config import (
    DEFAULT_BASE_MODEL,
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_TARGET_LENGTH,
    get_logger,
)
from src.question_generation.data_preparation import QuestionDataPreparator

logger = get_logger("QuestionTokenizer")


class QuestionTokenizer:
    """Manages tokenization, padding, truncation, and label preparation for T5."""

    def __init__(
        self,
        model_name: str = DEFAULT_BASE_MODEL,
        max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
        max_target_length: int = DEFAULT_MAX_TARGET_LENGTH,
        tokenizer: Optional[Union[PreTrainedTokenizer, PreTrainedTokenizerFast]] = None,
    ) -> None:
        """Initializes the tokenizer.

        Args:
            model_name: Hugging Face model identifier (e.g. 'google-t5/t5-small').
            max_input_length: Maximum tokens for context+answer input prompt (default: 512).
            max_target_length: Maximum tokens for generated target question (default: 64).
            tokenizer: Optional pre-instantiated tokenizer instance.
        """
        self.model_name = model_name
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            logger.info("Loading tokenizer for model '%s'...", model_name)
            try:
                # Try loading from local Hugging Face cache first to avoid network checks
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    @property
    def pad_token_id(self) -> int:
        """Returns the pad token ID used by the tokenizer."""
        return self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    @property
    def eos_token_id(self) -> int:
        """Returns the end-of-sequence token ID."""
        return self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 1

    def encode_input(
        self,
        context: str,
        answer: str,
        return_tensors: Optional[str] = "pt",
        padding: Union[bool, str] = "max_length",
        truncation: bool = True,
    ) -> Dict[str, Any]:
        """Encodes a single context and answer pair into T5 input tensors.

        Args:
            context: Passage context text.
            answer: Answer keyword or phrase.
            return_tensors: Tensor format ('pt', 'np', or None).
            padding: Padding strategy ('max_length', True, False).
            truncation: Whether to truncate beyond max_input_length.

        Returns:
            Dictionary containing 'input_ids' and 'attention_mask'.
        """
        prompt = QuestionDataPreparator.format_input(context, answer)
        encoded = self.tokenizer(
            prompt,
            max_length=self.max_input_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
        )
        return dict(encoded)

    def encode_batch(
        self,
        batch: Dict[str, List[Any]],
        padding: Union[bool, str] = "max_length",
    ) -> Dict[str, Any]:
        """Tokenizes a batch of examples for Hugging Face Dataset.map().

        Expects batch keys either:
        - 'source_text' and 'target_text' (from PreparedExample)
        OR
        - 'support', 'correct_answer', and 'question' (raw SciQ record format).

        Prepares:
        - input_ids: token IDs of input prompt
        - attention_mask: 1s for tokens, 0s for padding
        - labels: target question token IDs with pad tokens replaced by -100
        """
        if "source_text" in batch and "target_text" in batch:
            inputs = batch["source_text"]
            targets = batch["target_text"]
        elif "support" in batch and "correct_answer" in batch and "question" in batch:
            inputs = [
                QuestionDataPreparator.format_input(c, a)
                for c, a in zip(batch["support"], batch["correct_answer"])
            ]
            targets = [QuestionDataPreparator.format_target(q) for q in batch["question"]]
        else:
            raise KeyError(
                f"Batch missing expected keys. Available: {list(batch.keys())}"
            )

        # Tokenize inputs
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.max_input_length,
            padding=padding,
            truncation=True,
        )

        # Tokenize targets
        labels = self.tokenizer(
            text_target=targets,
            max_length=self.max_target_length,
            padding=padding,
            truncation=True,
        )

        # Replace padding token ids in labels with -100 so CrossEntropyLoss ignores them
        cleaned_labels = []
        pad_id = self.pad_token_id
        for label_seq in labels["input_ids"]:
            clean_seq = [
                token_id if token_id != pad_id else -100 for token_id in label_seq
            ]
            cleaned_labels.append(clean_seq)

        model_inputs["labels"] = cleaned_labels
        return model_inputs

    def decode(
        self,
        token_ids: Union[List[int], torch.Tensor],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        """Decodes token IDs into a human-readable question string.

        Args:
            token_ids: 1D sequence of token integers or 1D Tensor.
            skip_special_tokens: Exclude special tokens like </s>, <pad>.
            clean_up_tokenization_spaces: Standardize punctuation spacing.

        Returns:
            Decoded string.
        """
        if isinstance(token_ids, torch.Tensor):
            if token_ids.dim() > 1:
                token_ids = token_ids.squeeze(0)
            token_ids = token_ids.tolist()

        # Filter out negative mask tokens (-100) if decoding labels
        token_ids = [t for t in token_ids if t >= 0]
        decoded = self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )
        return decoded.strip()

    def batch_decode(
        self,
        sequences: Union[List[List[int]], torch.Tensor],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decodes a 2D batch of token sequences into strings."""
        if isinstance(sequences, torch.Tensor):
            sequences = sequences.tolist()

        results = []
        for seq in sequences:
            clean_seq = [t for t in seq if t >= 0]
            text = self.tokenizer.decode(clean_seq, skip_special_tokens=skip_special_tokens)
            results.append(text.strip())
        return results
