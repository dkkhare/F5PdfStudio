import re


def clean_text(text: str):
    """
    Normalize extraction noise without changing the document's structure.

    Preserve heading markers (including Markdown Heading 1/2), paragraph
    boundaries, poetry line breaks, dialogue punctuation and all visible text.
    """
    if text is None:
        return ""

    text = str(text)

    # Normalize platform-specific line endings before touching whitespace.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize common invisible characters introduced by PDF/Word extraction.
    text = text.replace("\ufeff", "")   # byte-order mark
    text = text.replace("\u00a0", " ") # non-breaking space
    text = text.replace("\u200b", "")  # zero-width space
    text = text.replace("\u2060", "")  # word joiner
    text = text.replace("\u00ad", "")  # soft hyphen

    # Remove the malformed comma-period ending left by older Text Editor versions.
    text = re.sub(r",[ \t]*\.$", ",", text, flags=re.MULTILINE)

    # Clean horizontal whitespace only; never join separate text lines.
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)

    # Keep one blank line between paragraphs, headings and verse blocks.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def detect_chapters(text: str):
    chapter_pattern = re.compile(
        # Require a real boundary after the heading keyword. Without this,
        # ordinary poetry lines beginning with words such as "भाग्य" were
        # incorrectly detected as a new "भाग" chapter.
        r"(?im)^(अध्याय|भाग|खंड|chapter|part)(?=$|[\s\-–—:])"
        r"\s*[-–—:]?\s*[\d०-९A-Za-z]*.*$"
    )

    matches = list(chapter_pattern.finditer(text))

    if not matches:
        return [{
            "title": "Complete document",
            "text": text,
        }]

    chapters = []

    # Keep all introductory content before the first detected chapter
    # heading. Previously this content was silently discarded whenever
    # the document contained at least one chapter heading.
    first_heading_start = matches[0].start()
    introduction = text[:first_heading_start].strip()
    if introduction:
        chapters.append({
            "title": "Introduction",
            "text": introduction,
        })

    for index, match in enumerate(matches):
        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(text)

        chapter_text = text[start:end].strip()
        if chapter_text:
            chapters.append({
                "title": match.group(0).strip(),
                "text": chapter_text,
            })

    return chapters


def split_for_tts(
    text: str,
    max_characters: int = 180,
    book_type: str = "Others",
) -> list[str]:
    """
    Split text into sections that are always within max_characters.

    Splitting preference:
    paragraph → sentence → comma/semicolon → words → hard characters
    """

    text = clean_text(text)

    if not text:
        return []

    # Poetry only: Word Heading 1–5 are standalone title sections.
    # Other non-empty lines are verse; group them in groups of four, flushing before
    # the next title and at end-of-book. A final partial group is retained.
    if str(book_type or "Others").strip().casefold() == "poetry":
        sections: list[str] = []
        verse_buffer: list[str] = []

        def flush_verse_buffer() -> None:
            while verse_buffer:
                group = verse_buffer[:4]
                del verse_buffer[:4]
                # Asterisk-only source lines occupy their original verse slot,
                # but are omitted from spoken text. Never pull lines forward
                # from the next group to fill the resulting gap.
                spoken_lines = [line for line in group if line]
                if spoken_lines:
                    sections.append("\n".join(spoken_lines))

        heading_pattern = re.compile(r"^#{1,5}\s+\S")

        def ensure_line_pause(value: str) -> str:
            """Add sentence-ending punctuation so TTS pauses between lines."""
            value = value.strip()
            # Remove a stale full stop appended after a comma by older versions.
            value = re.sub(r",\s*\.$", ",", value)
            if value and not re.search(r"[,.!?।॥…]$", value):
                value += "."
            return value

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if re.fullmatch(r"\*+", line):
                # Preserve this blank slot in the four-line grouping.
                verse_buffer.append("")
                if len(verse_buffer) == 4:
                    flush_verse_buffer()
                continue
            if not line:
                continue

            # A poetry title is recognized ONLY when the source Word
            # paragraph carries Heading 1–5 style, represented here by the
            # Markdown prefix added during document extraction. Never infer
            # a title from the line's position or its Hindi opening word.
            is_heading = bool(heading_pattern.match(line))

            if is_heading:
                flush_verse_buffer()
                title = re.sub(r"^#{1,5}\s+", "", line).strip()
                if title:
                    sections.append(ensure_line_pause(title))
                continue

            verse_buffer.append(ensure_line_pause(line))
            if len(verse_buffer) == 4:
                sections.append("\n".join(verse_buffer))
                verse_buffer.clear()

        flush_verse_buffer()
        return sections

    max_characters = max(
        80,
        int(max_characters),
    )

    def pack_words(
        value: str,
    ) -> list[str]:
        """
        Hard safety splitter for an oversized sentence.
        """

        words = value.split()
        results = []
        current = ""

        for word in words:
            # Handle malformed OCR strings having no spaces.
            if len(word) > max_characters:
                if current:
                    results.append(current)
                    current = ""

                for start in range(
                    0,
                    len(word),
                    max_characters,
                ):
                    results.append(
                        word[
                            start:
                            start + max_characters
                        ]
                    )

                continue

            candidate = (
                f"{current} {word}".strip()
            )

            if (
                current
                and len(candidate)
                > max_characters
            ):
                results.append(current)
                current = word
            else:
                current = candidate

        if current:
            results.append(current)

        return results

    def split_large_unit(
        value: str,
    ) -> list[str]:
        value = value.strip()

        if not value:
            return []

        if len(value) <= max_characters:
            return [value]

        # Prefer pauses at Hindi/English punctuation.
        clauses = re.split(
            r"(?<=[,;:।.!?])\s*",
            value,
        )

        results = []
        current = ""

        for clause in clauses:
            clause = clause.strip()

            if not clause:
                continue

            if len(clause) > max_characters:
                if current:
                    results.append(current)
                    current = ""

                results.extend(
                    pack_words(clause)
                )

                continue

            candidate = (
                f"{current} {clause}".strip()
            )

            if (
                current
                and len(candidate)
                > max_characters
            ):
                results.append(current)
                current = clause
            else:
                current = candidate

        if current:
            results.append(current)

        return results

    # First separate paragraphs.
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(
            r"\n\s*\n",
            text,
        )
        if paragraph.strip()
    ]

    small_units = []

    for paragraph in paragraphs:
        # Split at sentence-ending punctuation.
        sentences = re.split(
            r"(?<=[।.!?])\s+",
            paragraph,
        )

        for sentence in sentences:
            small_units.extend(
                split_large_unit(sentence)
            )

    # Pack small units without crossing the limit.
    sections = []
    current = ""

    for unit in small_units:
        unit = unit.strip()

        if not unit:
            continue

        candidate = (
            f"{current} {unit}".strip()
        )

        if (
            current
            and len(candidate)
            > max_characters
        ):
            sections.append(current)
            current = unit
        else:
            current = candidate

    if current:
        sections.append(current)

    # Final safety validation.
    oversized = [
        (index, len(section))
        for index, section in enumerate(
            sections,
            start=1,
        )
        if len(section) > max_characters
    ]

    if oversized:
        raise ValueError(
            "TTS splitting failed. Oversized sections: "
            + ", ".join(
                f"{index} ({length} characters)"
                for index, length in oversized
            )
        )

    return sections


def split_document_into_tts_chapters(
    text: str,
    max_characters: int = 180,
    book_type: str = "Others",
) -> list[dict]:
    """Return the exact chapter/section structure shared by Text Editor and audio production."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    result = []
    # Poetry has no text-based chapter detection: words such as "भाग"
    # at the start of a verse are ordinary poem text. Only Word Heading
    # 1–5 markers (preserved as Markdown prefixes) create title sections.
    chapters = (
        [{"title": "Poetry", "text": cleaned}]
        if str(book_type or "Others").strip().casefold() == "poetry"
        else detect_chapters(cleaned)
    )
    for index, chapter in enumerate(chapters, start=1):
        chapter_text = str(chapter.get("text") or "")
        sections = split_for_tts(
            chapter_text,
            int(max_characters),
            book_type=book_type or "Others",
        )
        result.append({
            "title": chapter.get("title") or f"Chapter {index}",
            "sections": sections,
        })
    return result
