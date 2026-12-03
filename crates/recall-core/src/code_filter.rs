/// Heuristic filter that removes source code blocks, stack traces, and syntax-heavy
/// snippets from browser/document OCR text while preserving natural language prose.
#[derive(Debug, Clone)]
pub struct CodeFilter {
    pub symbol_density_threshold: f32,
}

impl Default for CodeFilter {
    fn default() -> Self {
        Self {
            symbol_density_threshold: 0.22,
        }
    }
}

const CODE_SYMBOLS: &[char] = &[
    '{', '}', '[', ']', '(', ')', ';', '=', '<', '>', '&', '|', '/', '\\', '*', '~', '^', '$', '@',
    '#', '`', '_',
];

const CODE_LINE_PREFIXES: &[&str] = &[
    "fn ",
    "pub fn ",
    "pub async fn ",
    "async fn ",
    "pub struct ",
    "struct ",
    "pub enum ",
    "enum ",
    "impl ",
    "impl<",
    "trait ",
    "pub trait ",
    "use ",
    "mod ",
    "let ",
    "let mut ",
    "const ",
    "static ",
    "def ",
    "async def ",
    "class ",
    "import ",
    "from ",
    "export ",
    "function ",
    "return ",
    "#include",
    "#define",
    "#pragma",
    "SELECT ",
    "CREATE TABLE",
    "PRAGMA ",
    "package ",
    "func ",
    "type ",
    "interface ",
    "//",
    "/*",
    "*/",
    "<!--",
    "#!/",
];

const CODE_TOKENS: &[&str] = &[
    "::", "->", "=>", "!=", "==", "===", "!==", "&&", "||", "<<", ">>", "+=", "-=", "*=", "();",
    "});", "];", "};",
];

impl CodeFilter {
    pub fn new(symbol_density_threshold: f32) -> Self {
        Self {
            symbol_density_threshold,
        }
    }

    /// Returns `true` if a single line is likely source code, terminal output, or syntax noise.
    pub fn is_code_line(&self, raw_line: &str) -> bool {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return false;
        }

        // Single-brace or delimiter lines
        if trimmed.chars().all(|c| CODE_SYMBOLS.contains(&c) || c.is_whitespace()) {
            return true;
        }

        // Known code prefixes
        if CODE_LINE_PREFIXES.iter().any(|p| trimmed.starts_with(p)) {
            return true;
        }

        // Multi-character operators strongly correlated with code
        let token_hits = CODE_TOKENS.iter().filter(|t| trimmed.contains(**t)).count();
        if token_hits >= 2 {
            return true;
        }
        if token_hits == 1 && (trimmed.ends_with(';') || trimmed.ends_with('{') || trimmed.ends_with(',')) {
            return true;
        }

        // Trailing semicolon or opening brace on lines with parentheses (e.g. `foo(bar);`, `if (x) {`)
        if (trimmed.ends_with(';') || trimmed.ends_with('{'))
            && (trimmed.contains('(') || trimmed.contains('='))
        {
            return true;
        }

        // High density of programming symbols relative to non-whitespace characters
        let mut non_ws = 0usize;
        let mut sym_count = 0usize;
        let mut camel_or_snake_words = 0usize;
        let mut total_words = 0usize;

        for ch in trimmed.chars() {
            if !ch.is_whitespace() {
                non_ws += 1;
                if CODE_SYMBOLS.contains(&ch) {
                    sym_count += 1;
                }
            }
        }

        if non_ws >= 6 {
            let density = sym_count as f32 / non_ws as f32;
            if density >= self.symbol_density_threshold {
                return true;
            }
        }

        // Identifier-heavy lines (lots of snake_case / camelCase tokens with few plain words)
        for word in trimmed.split_whitespace() {
            total_words += 1;
            let clean = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            if is_code_identifier(clean) {
                camel_or_snake_words += 1;
            }
        }
        if total_words >= 3 && (camel_or_snake_words as f32 / total_words as f32) >= 0.65 {
            return true;
        }

        false
    }

    /// Strips code lines from OCR text while preserving natural language prose.
    pub fn filter_text(&self, text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            return String::new();
        }

        let mut flags: Vec<bool> = lines.iter().map(|l| self.is_code_line(l)).collect();

        // Contextual smoothing: if a very short non-prose line (<= 3 words) is directly
        // sandwiched between two code lines, treat it as part of the code block too.
        if lines.len() >= 3 {
            for i in 1..(lines.len() - 1) {
                if !flags[i] && flags[i - 1] && flags[i + 1] {
                    let word_count = lines[i].split_whitespace().count();
                    if word_count <= 3 {
                        flags[i] = true;
                    }
                }
            }
        }

        lines
            .into_iter()
            .zip(flags)
            .filter_map(|(line, is_code)| {
                let t = line.trim();
                if is_code || t.is_empty() {
                    None
                } else {
                    Some(t)
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn is_code_identifier(word: &str) -> bool {
    if word.len() < 4 {
        return false;
    }
    if word.contains('_') && word.chars().any(|c| c.is_alphabetic()) {
        return true;
    }
    // camelCase: starts lowercase, contains an uppercase letter in the middle
    let mut chars = word.chars();
    if let Some(first) = chars.next() {
        if first.is_lowercase() && chars.any(|c| c.is_uppercase()) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_code_blocks_but_keeps_turkish_and_english_prose() {
        let filter = CodeFilter::default();
        let sample = r#"
Rust ile Wayland ekran yakalama mimarisi hakkında notlar.
Aşağıdaki örnekte kanal üzerinden veri gönderiyoruz:
pub async fn send_frame(tx: &Sender<Frame>, frame: Frame) -> Result<()> {
    let payload = frame.encode_rgb()?;
    if payload.len() > 0 && tx.capacity() != 0 {
        tx.send(payload).await?;
    }
    Ok(())
}
Bu yaklaşım iGPU uyanmadan pil ömrünü koruyarak çalışır.
"#;
        let cleaned = filter.filter_text(sample);
        assert!(cleaned.contains("Rust ile Wayland ekran yakalama mimarisi"));
        assert!(cleaned.contains("Aşağıdaki örnekte kanal üzerinden veri gönderiyoruz:"));
        assert!(cleaned.contains("pil ömrünü koruyarak çalışır."));
        assert!(!cleaned.contains("pub async fn"));
        assert!(!cleaned.contains("encode_rgb"));
        assert!(!cleaned.contains("tx.send"));
    }

    #[test]
    fn keeps_normal_punctuation_and_urls_in_sentences() {
        let filter = CodeFilter::default();
        let prose = "Toplantı saat 14:30'da başlayacak; lütfen raporu (v2) önceden inceleyin.";
        assert!(!filter.is_code_line(prose));
    }
}
