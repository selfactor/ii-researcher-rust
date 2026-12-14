//! R13: parse Python literal argument values as data.
//!
//! Mirrors `ii_researcher/reasoning/utils.py::evaluate_ast_node` semantics
//! for source text: quoted and escaped strings, numbers (decimal, hex,
//! octal, binary, floats, complex forms accepted by `ast.literal_eval`),
//! `True`/`False`/`None`, and nested list, tuple, dict, and set literals.
//! Executable expressions (names, calls, attributes, operators other than
//! the narrow unary/complex forms `literal_eval` accepts, f-strings, and
//! starred elements) are rejected. No Python evaluation happens anywhere
//! in this module.
//!
//! Named Unicode escapes `\N{...}` resolve through the generated
//! tables in [`crate::reasoning::unicode_names`] (plain names,
//! algorithmic ideograph and Hangul syllable names, and verified
//! aliases), matching Python's `unicodedata.lookup`. Multi-character
//! named sequences are not supported.

use std::fmt;

use crate::error::ServiceError;

/// A Python literal value, as produced by `evaluate_ast_node`.
///
/// Dict entries keep insertion order with Python overwrite semantics:
/// a repeated key replaces the value but keeps its first position.
/// Sets keep first-occurrence order (Python set iteration order is
/// hash-based and not a stable contract).
#[derive(Debug, Clone, PartialEq)]
pub enum LiteralValue {
    /// Python `None`.
    None,
    /// Python `True` / `False`.
    Bool(bool),
    /// Python `int` (arbitrary precision in Python; `i128` here, so
    /// literals outside that range are rejected).
    Int(i128),
    /// Python `float`.
    Float(f64),
    /// Python `complex` as `(real, imaginary)` float components.
    Complex(f64, f64),
    /// Python `str`.
    String(String),
    /// Python `bytes`.
    Bytes(Vec<u8>),
    /// Python `list`.
    List(Vec<LiteralValue>),
    /// Python `tuple`.
    Tuple(Vec<LiteralValue>),
    /// Python `dict` as ordered `(key, value)` pairs.
    Dict(Vec<(LiteralValue, LiteralValue)>),
    /// Python `set` in first-occurrence order.
    Set(Vec<LiteralValue>),
    /// Python `Ellipsis` (`...`).
    Ellipsis,
}

impl LiteralValue {
    /// Look up a string key in a dict value, if present.
    pub fn dict_get_str(&self, key: &str) -> Option<&LiteralValue> {
        match self {
            LiteralValue::Dict(entries) => entries
                .iter()
                .find(|(k, _)| matches!(k, LiteralValue::String(s) if s == key))
                .map(|(_, v)| v),
            _ => None,
        }
    }

    /// The elements of a list or tuple value, if this is one.
    pub fn as_sequence(&self) -> Option<&[LiteralValue]> {
        match self {
            LiteralValue::List(items) | LiteralValue::Tuple(items) => Some(items),
            _ => None,
        }
    }

    /// Whether Python would allow this value as a dict key or set member.
    pub fn is_hashable(&self) -> bool {
        match self {
            LiteralValue::List(_) | LiteralValue::Dict(_) | LiteralValue::Set(_) => false,
            LiteralValue::Tuple(items) => items.iter().all(LiteralValue::is_hashable),
            _ => true,
        }
    }
}

impl From<&str> for LiteralValue {
    fn from(value: &str) -> Self {
        LiteralValue::String(value.to_string())
    }
}

impl From<String> for LiteralValue {
    fn from(value: String) -> Self {
        LiteralValue::String(value)
    }
}

impl From<bool> for LiteralValue {
    fn from(value: bool) -> Self {
        LiteralValue::Bool(value)
    }
}

impl From<i64> for LiteralValue {
    fn from(value: i64) -> Self {
        LiteralValue::Int(i128::from(value))
    }
}

impl From<f64> for LiteralValue {
    fn from(value: f64) -> Self {
        LiteralValue::Float(value)
    }
}

/// Why a literal could not be read as data.
#[derive(Debug, Clone, PartialEq)]
pub enum LiteralError {
    /// Input ended where more tokens were required.
    UnexpectedEnd,
    /// A character that cannot start or continue a literal.
    UnexpectedChar(char),
    /// Extra tokens after a complete literal.
    TrailingCharacters,
    /// A string literal never closed.
    UnterminatedString,
    /// Malformed numeric literal (bad digits, underscores, or zeros).
    InvalidNumber(String),
    /// Integer literal outside the `i128` range.
    IntegerOverflow(String),
    /// A bare name other than `True`, `False`, or `None`.
    UnsupportedName(String),
    /// An expression form `ast.literal_eval` rejects (unary operand,
    /// f-string, unsupported escape, complex shape, and similar).
    UnsupportedExpression(String),
    /// A list, dict, or set used where Python requires a hashable key.
    UnhashableKey,
}

impl fmt::Display for LiteralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiteralError::UnexpectedEnd => write!(f, "unexpected end of literal input"),
            LiteralError::UnexpectedChar(c) => {
                write!(f, "unexpected character {c:?} in literal")
            }
            LiteralError::TrailingCharacters => {
                write!(f, "trailing characters after literal")
            }
            LiteralError::UnterminatedString => write!(f, "unterminated string literal"),
            LiteralError::InvalidNumber(tok) => {
                write!(f, "invalid numeric literal: {tok}")
            }
            LiteralError::IntegerOverflow(tok) => {
                write!(f, "integer literal out of range: {tok}")
            }
            LiteralError::UnsupportedName(name) => {
                write!(f, "Cannot evaluate name: {name}")
            }
            LiteralError::UnsupportedExpression(msg) => {
                write!(f, "Cannot evaluate complex expression: {msg}")
            }
            LiteralError::UnhashableKey => {
                write!(f, "unhashable type used as a dict key or set member")
            }
        }
    }
}

impl std::error::Error for LiteralError {}

impl From<LiteralError> for ServiceError {
    /// Parse failures surface at the service boundary as input errors.
    fn from(err: LiteralError) -> Self {
        ServiceError::input(err.to_string())
    }
}

/// Parse `source` as one Python literal, mirroring `evaluate_ast_node`
/// over `ast.literal_eval`-accepted forms. The whole input (modulo
/// surrounding whitespace and comments) must be consumed.
pub fn parse_literal(source: &str) -> Result<LiteralValue, LiteralError> {
    let mut parser = Parser::new(source);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if !parser.at_end() {
        return Err(LiteralError::TrailingCharacters);
    }
    Ok(value)
}

/// Python equality for dict/set membership: `1 == True == 1.0 == 1+0j`.
pub(crate) fn py_hash_equal(a: &LiteralValue, b: &LiteralValue) -> bool {
    if let (LiteralValue::Int(x), LiteralValue::Int(y)) = (a, b) {
        return x == y;
    }
    fn as_numeric(v: &LiteralValue) -> Option<(f64, f64)> {
        match v {
            LiteralValue::Bool(b) => Some((f64::from(*b), 0.0)),
            LiteralValue::Int(i) => Some((*i as f64, 0.0)),
            LiteralValue::Float(f) => Some((*f, 0.0)),
            LiteralValue::Complex(re, im) => Some((*re, *im)),
            _ => None,
        }
    }
    if let (Some((ar, ai)), Some((br, bi))) = (as_numeric(a), as_numeric(b)) {
        return ar == br && ai == bi;
    }
    match (a, b) {
        (LiteralValue::None, LiteralValue::None) => true,
        (LiteralValue::Ellipsis, LiteralValue::Ellipsis) => true,
        (LiteralValue::String(x), LiteralValue::String(y)) => x == y,
        (LiteralValue::Bytes(x), LiteralValue::Bytes(y)) => x == y,
        (LiteralValue::Tuple(x), LiteralValue::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(u, v)| py_hash_equal(u, v))
        }
        _ => false,
    }
}

fn dict_insert(
    entries: &mut Vec<(LiteralValue, LiteralValue)>,
    key: LiteralValue,
    value: LiteralValue,
) {
    for entry in entries.iter_mut() {
        if py_hash_equal(&entry.0, &key) {
            entry.1 = value;
            return;
        }
    }
    entries.push((key, value));
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn new(source: &str) -> Self {
        Parser {
            chars: source.chars().collect(),
            pos: 0,
        }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.chars.len()
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn skip_ws(&mut self) {
        loop {
            while matches!(self.peek(), Some(c) if c.is_whitespace()) {
                self.pos += 1;
            }
            if self.peek() == Some('#') {
                while matches!(self.peek(), Some(c) if c != '\n') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, want: char) -> Result<(), LiteralError> {
        self.skip_ws();
        if self.peek() == Some(want) {
            self.pos += 1;
            Ok(())
        } else {
            Err(match self.peek() {
                Some(c) => LiteralError::UnexpectedChar(c),
                None => LiteralError::UnexpectedEnd,
            })
        }
    }

    /// Parse one value, including the narrow unary and complex forms
    /// `ast.literal_eval` accepts: `sign + number` and
    /// `real (+|-) imaginary`.
    fn parse_value(&mut self) -> Result<LiteralValue, LiteralError> {
        let left = self.parse_unary_or_atom()?;
        let real = match &left {
            LiteralValue::Int(i) => Some(*i as f64),
            LiteralValue::Float(f) => Some(*f),
            _ => None,
        };
        let Some(real) = real else {
            return Ok(left);
        };
        let save = self.pos;
        self.skip_ws();
        if !matches!(self.peek(), Some('+') | Some('-')) {
            self.pos = save;
            return Ok(left);
        }
        let op = self.bump().expect("checked above");
        let imag = self.parse_direct_imag()?;
        Ok(LiteralValue::Complex(
            real,
            if op == '+' { imag } else { -imag },
        ))
    }

    fn parse_unary_or_atom(&mut self) -> Result<LiteralValue, LiteralError> {
        self.skip_ws();
        if matches!(self.peek(), Some('+') | Some('-')) {
            let sign = self.bump().expect("checked above");
            let (operand, _) = self.parse_direct_number()?;
            return negate_number(operand, sign);
        }
        self.parse_atom()
    }

    /// A bare number token, optionally wrapped in grouping parentheses.
    /// Returns the value and whether it carried a `j` suffix.
    fn parse_direct_number(&mut self) -> Result<(LiteralValue, bool), LiteralError> {
        self.skip_ws();
        if self.peek() == Some('(') {
            self.pos += 1;
            let inner = self.parse_direct_number()?;
            self.skip_ws();
            if self.peek() == Some(')') {
                self.pos += 1;
                return Ok(inner);
            }
            return Err(LiteralError::UnsupportedExpression(
                "unary operand must be a number".to_string(),
            ));
        }
        match self.peek() {
            Some(c) if c.is_ascii_digit() => self.parse_number_token(),
            Some('.') if matches!(self.peek_at(1), Some(d) if d.is_ascii_digit()) => {
                self.parse_number_token()
            }
            Some(_) => Err(LiteralError::UnsupportedExpression(
                "unary operand must be a number".to_string(),
            )),
            None => Err(LiteralError::UnexpectedEnd),
        }
    }

    /// The imaginary magnitude of a direct imaginary number token.
    fn parse_direct_imag(&mut self) -> Result<f64, LiteralError> {
        let (value, imag) = self.parse_direct_number()?;
        if !imag {
            return Err(LiteralError::UnsupportedExpression(
                "complex operand must be imaginary".to_string(),
            ));
        }
        match value {
            LiteralValue::Complex(_, im) => Ok(im),
            _ => Err(LiteralError::UnsupportedExpression(
                "complex operand must be imaginary".to_string(),
            )),
        }
    }

    fn parse_atom(&mut self) -> Result<LiteralValue, LiteralError> {
        self.skip_ws();
        match self.peek() {
            None => Err(LiteralError::UnexpectedEnd),
            Some('(') => self.parse_paren(),
            Some('[') => self.parse_list(),
            Some('{') => self.parse_dict_or_set(),
            Some(c) if c.is_ascii_digit() => Ok(self.parse_number_token()?.0),
            Some('.') if matches!(self.peek_at(1), Some(d) if d.is_ascii_digit()) => {
                Ok(self.parse_number_token()?.0)
            }
            Some('.') => {
                if self.peek_at(1) == Some('.') && self.peek_at(2) == Some('.') {
                    self.pos += 3;
                    Ok(LiteralValue::Ellipsis)
                } else {
                    Err(LiteralError::UnexpectedChar('.'))
                }
            }
            Some(c) if c == '"' || c == '\'' || self.is_string_start() => {
                self.parse_string_with_concat()
            }
            Some(c) if c == '_' || c.is_alphabetic() => self.parse_name(),
            Some(c) => Err(LiteralError::UnexpectedChar(c)),
        }
    }

    fn parse_paren(&mut self) -> Result<LiteralValue, LiteralError> {
        self.pos += 1; // '('
        self.skip_ws();
        if self.peek() == Some(')') {
            self.pos += 1;
            return Ok(LiteralValue::Tuple(Vec::new()));
        }
        let first = self.parse_value()?;
        self.skip_ws();
        if self.peek() == Some(',') {
            let mut elems = vec![first];
            loop {
                self.pos += 1; // ','
                self.skip_ws();
                if self.peek() == Some(')') {
                    self.pos += 1;
                    return Ok(LiteralValue::Tuple(elems));
                }
                elems.push(self.parse_value()?);
                self.skip_ws();
                match self.peek() {
                    Some(',') => continue,
                    Some(')') => {
                        self.pos += 1;
                        return Ok(LiteralValue::Tuple(elems));
                    }
                    Some(c) => return Err(LiteralError::UnexpectedChar(c)),
                    None => return Err(LiteralError::UnexpectedEnd),
                }
            }
        }
        self.expect(')')?;
        Ok(first)
    }

    fn parse_list(&mut self) -> Result<LiteralValue, LiteralError> {
        self.pos += 1; // '['
        let mut elems = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(LiteralValue::List(elems));
        }
        loop {
            elems.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(']') {
                        self.pos += 1;
                        break;
                    }
                }
                Some(']') => {
                    self.pos += 1;
                    break;
                }
                Some(c) => return Err(LiteralError::UnexpectedChar(c)),
                None => return Err(LiteralError::UnexpectedEnd),
            }
        }
        Ok(LiteralValue::List(elems))
    }

    fn parse_dict_or_set(&mut self) -> Result<LiteralValue, LiteralError> {
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(LiteralValue::Dict(Vec::new()));
        }
        if self.peek() == Some('*') {
            return Err(LiteralError::UnsupportedExpression(
                "** unpacking in a dict display".to_string(),
            ));
        }
        let first = self.parse_value()?;
        self.skip_ws();
        if self.peek() == Some(':') {
            if !first.is_hashable() {
                return Err(LiteralError::UnhashableKey);
            }
            let mut entries: Vec<(LiteralValue, LiteralValue)> = Vec::new();
            let mut key = first;
            loop {
                self.expect(':')?;
                let value = self.parse_value()?;
                dict_insert(&mut entries, key, value);
                self.skip_ws();
                match self.peek() {
                    Some(',') => {
                        self.pos += 1;
                        self.skip_ws();
                        if self.peek() == Some('}') {
                            self.pos += 1;
                            return Ok(LiteralValue::Dict(entries));
                        }
                        key = self.parse_value()?;
                        if !key.is_hashable() {
                            return Err(LiteralError::UnhashableKey);
                        }
                        self.skip_ws();
                        if self.peek() != Some(':') {
                            return Err(match self.peek() {
                                Some(c) => LiteralError::UnexpectedChar(c),
                                None => LiteralError::UnexpectedEnd,
                            });
                        }
                    }
                    Some('}') => {
                        self.pos += 1;
                        return Ok(LiteralValue::Dict(entries));
                    }
                    Some(c) => return Err(LiteralError::UnexpectedChar(c)),
                    None => return Err(LiteralError::UnexpectedEnd),
                }
            }
        }
        if !first.is_hashable() {
            return Err(LiteralError::UnhashableKey);
        }
        let mut elems = vec![first];
        loop {
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some('}') {
                        self.pos += 1;
                        break;
                    }
                    let elem = self.parse_value()?;
                    if !elem.is_hashable() {
                        return Err(LiteralError::UnhashableKey);
                    }
                    if !elems.iter().any(|e| py_hash_equal(e, &elem)) {
                        elems.push(elem);
                    }
                }
                Some('}') => {
                    self.pos += 1;
                    break;
                }
                Some(c) => return Err(LiteralError::UnexpectedChar(c)),
                None => return Err(LiteralError::UnexpectedEnd),
            }
        }
        Ok(LiteralValue::Set(elems))
    }

    fn parse_name(&mut self) -> Result<LiteralValue, LiteralError> {
        let start = self.pos;
        while matches!(self.peek(), Some(c) if c == '_' || c.is_alphanumeric()) {
            self.pos += 1;
        }
        let name: String = self.chars[start..self.pos].iter().collect();
        match name.as_str() {
            "True" => Ok(LiteralValue::Bool(true)),
            "False" => Ok(LiteralValue::Bool(false)),
            "None" => Ok(LiteralValue::None),
            _ => Err(LiteralError::UnsupportedName(name)),
        }
    }
}

impl Parser {
    fn parse_number_token(&mut self) -> Result<(LiteralValue, bool), LiteralError> {
        let start = self.pos;
        // Radix-prefixed integers: 0x.., 0o.., 0b..
        if self.peek() == Some('0')
            && matches!(self.peek_at(1), Some('x' | 'X' | 'o' | 'O' | 'b' | 'B'))
        {
            let radix = match self.peek_at(1).expect("checked above") {
                'x' | 'X' => 16,
                'o' | 'O' => 8,
                _ => 2,
            };
            self.pos += 2;
            let body_start = self.pos;
            while matches!(self.peek(), Some(c) if c.is_ascii_alphanumeric() || c == '_') {
                self.pos += 1;
            }
            let body: String = self.chars[body_start..self.pos].iter().collect();
            let token: String = self.chars[start..self.pos].iter().collect();
            let valid = !body.is_empty()
                && !body.ends_with('_')
                && !body.contains("__")
                && body
                    .chars()
                    .filter(|c| *c != '_')
                    .all(|c| c.is_digit(radix));
            if !valid {
                return Err(LiteralError::InvalidNumber(token));
            }
            let digits: String = body.chars().filter(|c| *c != '_').collect();
            if digits.is_empty() {
                return Err(LiteralError::InvalidNumber(token));
            }
            return i128::from_str_radix(&digits, radix)
                .map(|v| (LiteralValue::Int(v), false))
                .map_err(|_| LiteralError::IntegerOverflow(token));
        }

        let eat_digits = |p: &mut Parser| {
            while matches!(p.peek(), Some(c) if c.is_ascii_digit() || c == '_') {
                p.pos += 1;
            }
        };
        eat_digits(self);
        let mut has_dot = false;
        if self.peek() == Some('.') {
            has_dot = true;
            self.pos += 1;
            eat_digits(self);
        }
        let mut has_exp = false;
        if matches!(self.peek(), Some('e') | Some('E')) {
            has_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.pos += 1;
            }
            eat_digits(self);
        }
        let mut imag = false;
        if matches!(self.peek(), Some('j') | Some('J')) {
            imag = true;
            self.pos += 1;
        }
        let token: String = self.chars[start..self.pos].iter().collect();
        let mantissa = if imag {
            &token[..token.len() - 1]
        } else {
            &token[..]
        };
        let invalid = || LiteralError::InvalidNumber(token.clone());
        let (int_run, frac_run, exp_run) = match mantissa.find(['e', 'E']) {
            Some(idx) => {
                let exp_part = &mantissa[idx + 1..];
                let exp_digits = exp_part.trim_start_matches(['+', '-']);
                let head = &mantissa[..idx];
                match head.find('.') {
                    Some(dot) => (&head[..dot], Some(&head[dot + 1..]), Some(exp_digits)),
                    None => (head, None, Some(exp_digits)),
                }
            }
            None => match mantissa.find('.') {
                Some(dot) => (&mantissa[..dot], Some(&mantissa[dot + 1..]), None),
                None => (mantissa, None, None),
            },
        };
        let run_ok = |run: &str, allow_empty: bool| -> bool {
            (allow_empty || !run.is_empty())
                && !run.starts_with('_')
                && !run.ends_with('_')
                && !run.contains("__")
        };
        if !run_ok(int_run, true)
            || frac_run.is_some_and(|r| !run_ok(r, true))
            || exp_run.is_some_and(|r| !run_ok(r, false))
        {
            return Err(invalid());
        }
        let digit_count = |run: &str| run.chars().filter(|c| c.is_ascii_digit()).count();
        if digit_count(int_run) + frac_run.map_or(0, digit_count) == 0 {
            return Err(invalid());
        }
        if !has_dot && !has_exp {
            let digits: String = int_run.chars().filter(|c| *c != '_').collect();
            if digits.len() > 1 && digits.starts_with('0') && digits.chars().any(|c| c != '0') {
                return Err(invalid());
            }
        }
        let cleaned: String = mantissa.chars().filter(|c| *c != '_').collect();
        if imag {
            let f: f64 = cleaned.parse().map_err(|_| invalid())?;
            return Ok((LiteralValue::Complex(0.0, f), true));
        }
        if has_dot || has_exp {
            let f: f64 = cleaned.parse().map_err(|_| invalid())?;
            Ok((LiteralValue::Float(f), false))
        } else {
            cleaned
                .parse::<i128>()
                .map(|v| (LiteralValue::Int(v), false))
                .map_err(|_| LiteralError::IntegerOverflow(token.clone()))
        }
    }

    fn is_string_start(&self) -> bool {
        let mut i = self.pos;
        match self.peek() {
            Some('"') | Some('\'') => true,
            Some(c) if "rRbBuUfF".contains(c) => {
                while i < self.chars.len() && "rRbBuUfF".contains(self.chars[i]) {
                    i += 1;
                }
                i < self.chars.len() && matches!(self.chars[i], '"' | '\'')
            }
            _ => false,
        }
    }

    fn parse_string_with_concat(&mut self) -> Result<LiteralValue, LiteralError> {
        let mut value = self.parse_string_literal()?;
        loop {
            let save = self.pos;
            self.skip_ws();
            if !self.is_string_start() {
                self.pos = save;
                return Ok(value);
            }
            let next = self.parse_string_literal()?;
            match (&mut value, next) {
                (LiteralValue::String(a), LiteralValue::String(b)) => a.push_str(&b),
                (LiteralValue::Bytes(a), LiteralValue::Bytes(b)) => a.extend(b),
                _ => {
                    return Err(LiteralError::UnsupportedExpression(
                        "cannot mix bytes and nonbytes literals".to_string(),
                    ));
                }
            }
        }
    }

    fn parse_string_literal(&mut self) -> Result<LiteralValue, LiteralError> {
        let mut prefix = String::new();
        while matches!(self.peek(), Some(c) if "rRbBuUfF".contains(c)) {
            prefix.push(self.bump().expect("checked above"));
        }
        let lower = prefix.to_ascii_lowercase();
        if !matches!(
            lower.as_str(),
            "" | "r" | "b" | "u" | "f" | "rb" | "br" | "rf" | "fr"
        ) {
            return Err(LiteralError::UnsupportedExpression(format!(
                "invalid string prefix {prefix:?}"
            )));
        }
        if lower.contains('f') {
            return Err(LiteralError::UnsupportedExpression(
                "f-string literals".to_string(),
            ));
        }
        let is_bytes = lower.contains('b');
        let is_raw = lower.contains('r');
        let quote = match self.bump() {
            Some(q @ ('"' | '\'')) => q,
            Some(c) => return Err(LiteralError::UnexpectedChar(c)),
            None => return Err(LiteralError::UnexpectedEnd),
        };
        let triple = self.peek() == Some(quote) && self.peek_at(1) == Some(quote);
        if triple {
            self.pos += 2;
        }
        let mut text = String::new();
        let mut raw_bytes: Vec<u8> = Vec::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(LiteralError::UnterminatedString);
            };
            if c == '\n' && !triple {
                return Err(LiteralError::UnterminatedString);
            }
            if c == quote
                && (!triple || (self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote)))
            {
                self.pos += if triple { 3 } else { 1 };
                break;
            }
            if c == '\\' {
                if is_raw {
                    self.pos += 1;
                    let escaped = self.bump().ok_or(LiteralError::UnterminatedString)?;
                    push_char(&mut text, &mut raw_bytes, is_bytes, '\\')?;
                    push_char(&mut text, &mut raw_bytes, is_bytes, escaped)?;
                    continue;
                }
                if self.peek_at(1) == Some('\n') {
                    self.pos += 2;
                    continue;
                }
                self.pos += 1;
                let e = self.bump().ok_or(LiteralError::UnterminatedString)?;
                match e {
                    '\n' => continue,
                    'n' => push_char(&mut text, &mut raw_bytes, is_bytes, '\n')?,
                    'r' => push_char(&mut text, &mut raw_bytes, is_bytes, '\r')?,
                    't' => push_char(&mut text, &mut raw_bytes, is_bytes, '\t')?,
                    'a' => push_char(&mut text, &mut raw_bytes, is_bytes, '\u{7}')?,
                    'b' => push_char(&mut text, &mut raw_bytes, is_bytes, '\u{8}')?,
                    'f' => push_char(&mut text, &mut raw_bytes, is_bytes, '\u{c}')?,
                    'v' => push_char(&mut text, &mut raw_bytes, is_bytes, '\u{b}')?,
                    '\\' | '\'' | '"' => push_char(&mut text, &mut raw_bytes, is_bytes, e)?,
                    '0'..='7' => {
                        let mut val = e.to_digit(8).expect("checked octal");
                        let mut n = 1;
                        while n < 3 {
                            match self.peek() {
                                Some(d @ ('0'..='7')) => {
                                    val = val * 8 + d.to_digit(8).expect("checked octal");
                                    self.pos += 1;
                                    n += 1;
                                }
                                _ => break,
                            }
                        }
                        if is_bytes {
                            raw_bytes.push((val & 0xff) as u8);
                        } else {
                            let ch = char::from_u32(val).ok_or_else(|| {
                                LiteralError::UnsupportedExpression("octal escape".into())
                            })?;
                            text.push(ch);
                        }
                    }
                    'x' => {
                        let val = self.read_hex(2)?;
                        if is_bytes {
                            raw_bytes.push(val as u8);
                        } else {
                            text.push(char::from_u32(val).expect("byte value is a char"));
                        }
                    }
                    'u' if !is_bytes => {
                        let val = self.read_hex(4)?;
                        let ch = char::from_u32(val).ok_or_else(|| {
                            LiteralError::UnsupportedExpression("unicode escape".into())
                        })?;
                        text.push(ch);
                    }
                    'U' if !is_bytes => {
                        let val = self.read_hex(8)?;
                        let ch = char::from_u32(val).ok_or_else(|| {
                            LiteralError::UnsupportedExpression("unicode escape".into())
                        })?;
                        text.push(ch);
                    }
                    'N' if !is_bytes => {
                        if self.peek() != Some('{') {
                            return Err(LiteralError::UnsupportedExpression(
                                "malformed \\N character escape".to_string(),
                            ));
                        }
                        self.pos += 1;
                        let mut name = String::new();
                        loop {
                            match self.bump() {
                                Some('}') => break,
                                Some(c) if c != '\n' => name.push(c),
                                _ => {
                                    return Err(LiteralError::UnsupportedExpression(
                                        "malformed \\N character escape".to_string(),
                                    ));
                                }
                            }
                        }
                        if name.is_empty() {
                            return Err(LiteralError::UnsupportedExpression(
                                "malformed \\N character escape".to_string(),
                            ));
                        }
                        let ch = crate::reasoning::unicode_names::lookup_unicode_name(&name)
                            .ok_or_else(|| {
                                LiteralError::UnsupportedExpression(format!(
                                    "unknown Unicode character name {name:?}"
                                ))
                            })?;
                        text.push(ch);
                    }
                    _ => {
                        push_char(&mut text, &mut raw_bytes, is_bytes, '\\')?;
                        push_char(&mut text, &mut raw_bytes, is_bytes, e)?;
                    }
                }
                continue;
            }
            self.pos += 1;
            push_char(&mut text, &mut raw_bytes, is_bytes, c)?;
        }
        if is_bytes {
            Ok(LiteralValue::Bytes(raw_bytes))
        } else {
            Ok(LiteralValue::String(text))
        }
    }

    fn read_hex(&mut self, digits: usize) -> Result<u32, LiteralError> {
        let mut val: u32 = 0;
        for _ in 0..digits {
            let Some(c) = self.peek() else {
                return Err(LiteralError::UnterminatedString);
            };
            let Some(d) = c.to_digit(16) else {
                return Err(LiteralError::UnsupportedExpression(
                    "truncated hex escape".to_string(),
                ));
            };
            val = val * 16 + d;
            self.pos += 1;
        }
        Ok(val)
    }
}

fn push_char(
    text: &mut String,
    bytes: &mut Vec<u8>,
    is_bytes: bool,
    c: char,
) -> Result<(), LiteralError> {
    if is_bytes {
        if (c as u32) > 0x7f {
            return Err(LiteralError::UnsupportedExpression(
                "bytes can only contain ASCII literal characters".to_string(),
            ));
        }
        bytes.push(c as u8);
    } else {
        text.push(c);
    }
    Ok(())
}

fn negate_number(value: LiteralValue, sign: char) -> Result<LiteralValue, LiteralError> {
    if sign == '+' {
        return Ok(value);
    }
    match value {
        LiteralValue::Int(i) => i
            .checked_neg()
            .map(LiteralValue::Int)
            .ok_or_else(|| LiteralError::IntegerOverflow(i.to_string())),
        LiteralValue::Float(f) => Ok(LiteralValue::Float(-f)),
        LiteralValue::Complex(re, im) => Ok(LiteralValue::Complex(-re, -im)),
        _ => Err(LiteralError::UnsupportedExpression(
            "unary operand must be a number".to_string(),
        )),
    }
}

/// Python `repr` spelling of a float (`str(float)` is identical).
pub fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return if value.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        };
    }
    if value.is_infinite() {
        return if value < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let negative = value.is_sign_negative();
    let sci = format!("{:e}", value.abs());
    let (mantissa, exp_str) = sci.split_once('e').expect("LowerExp has an exponent");
    let exp: i32 = exp_str.parse().expect("exponent digits");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let body = if (-4..=15).contains(&exp) {
        if exp >= 0 {
            let int_len = (exp + 1) as usize;
            let mut int_part: String = digits.chars().take(int_len).collect();
            while int_part.len() < int_len {
                int_part.push('0');
            }
            let frac = if digits.len() > int_len {
                &digits[int_len..]
            } else {
                "0"
            };
            format!("{int_part}.{frac}")
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let mut out = String::new();
        out.push(digits.chars().next().expect("at least one digit"));
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let magnitude = exp.abs().to_string();
        if magnitude.len() < 2 {
            out.push('0');
        }
        out.push_str(&magnitude);
        out
    };
    if negative {
        format!("-{body}")
    } else {
        body
    }
}

/// Python `str` spelling of a complex value.
pub fn py_complex_str(real: f64, imag: f64) -> String {
    fn component(x: f64) -> String {
        let s = py_float_repr(x);
        match s.strip_suffix(".0") {
            Some(stripped) if !s.contains('e') => stripped.to_string(),
            _ => s,
        }
    }
    if real == 0.0 && !real.is_sign_negative() {
        format!("{}j", component(imag))
    } else {
        let im = component(imag);
        let sign = if im.starts_with('-') { "" } else { "+" };
        format!("({}{}{}j)", component(real), sign, im)
    }
}

impl LiteralValue {
    /// Python `str(value)` spelling.
    pub fn to_python_string(&self) -> String {
        match self {
            LiteralValue::None => "None".to_string(),
            LiteralValue::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            LiteralValue::Int(i) => i.to_string(),
            LiteralValue::Float(f) => py_float_repr(*f),
            LiteralValue::Complex(re, im) => py_complex_str(*re, *im),
            LiteralValue::String(s) => s.clone(),
            LiteralValue::Bytes(b) => py_repr_bytes(b),
            LiteralValue::List(items) => {
                let parts: Vec<String> = items.iter().map(LiteralValue::to_python_repr).collect();
                format!("[{}]", parts.join(", "))
            }
            LiteralValue::Tuple(items) => {
                let parts: Vec<String> = items.iter().map(LiteralValue::to_python_repr).collect();
                if items.len() == 1 {
                    format!("({},)", parts[0])
                } else {
                    format!("({})", parts.join(", "))
                }
            }
            LiteralValue::Dict(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.to_python_repr(), v.to_python_repr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            LiteralValue::Set(items) => {
                if items.is_empty() {
                    "set()".to_string()
                } else {
                    let parts: Vec<String> =
                        items.iter().map(LiteralValue::to_python_repr).collect();
                    format!("{{{}}}", parts.join(", "))
                }
            }
            LiteralValue::Ellipsis => "Ellipsis".to_string(),
        }
    }

    /// Python `repr(value)` spelling.
    pub fn to_python_repr(&self) -> String {
        match self {
            LiteralValue::String(s) => py_repr_str(s),
            LiteralValue::Bytes(b) => py_repr_bytes(b),
            _ => self.to_python_string(),
        }
    }
}

/// Python `repr` of a string: quote choice and escapes included.
pub fn py_repr_str(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if c == quote => {
                out.push('\\');
                out.push(c);
            }
            _ if py_is_printable(c) => out.push(c),
            _ => {
                let code = c as u32;
                if code <= 0xff {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xffff {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// Python `repr` of a bytes value.
pub fn py_repr_bytes(value: &[u8]) -> String {
    let quote: u8 = if value.contains(&b'\'') && !value.contains(&b'"') {
        b'"'
    } else {
        b'\''
    };
    let mut out = String::from("b");
    out.push(quote as char);
    for &b in value {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ if b == quote => {
                out.push('\\');
                out.push(b as char);
            }
            0x20..=0x7e => out.push(b as char),
            _ => out.push_str(&format!("\\x{b:02x}")),
        }
    }
    out.push(quote as char);
    out
}

fn py_is_printable(c: char) -> bool {
    if c.is_control() {
        return false;
    }
    !matches!(
        c,
        '\u{00ad}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{feff}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(src: &str) -> LiteralValue {
        parse_literal(src).unwrap_or_else(|e| panic!("{src:?} should parse: {e}"))
    }

    fn bad(src: &str) {
        assert!(parse_literal(src).is_err(), "{src:?} should be rejected");
    }

    fn s(text: &str) -> LiteralValue {
        LiteralValue::String(text.to_string())
    }

    #[test]
    fn strings_quoted_and_escaped() {
        assert_eq!(ok("'abc'"), s("abc"));
        assert_eq!(ok("\"a\\nb\\t\\\\\""), s("a\nb\t\\"));
        assert_eq!(ok(r"'\x41é😀'"), s("Aé😀"));
        assert_eq!(ok(r"'\101'"), s("A"));
        assert_eq!(ok(r"'\d'"), s("\\d"));
        assert_eq!(ok("'a' 'b'"), s("ab"));
        assert_eq!(ok("'''multi\nline'''"), s("multi\nline"));
        assert_eq!(ok(r"r'\n'"), s("\\n"));
        assert_eq!(ok("\"a\\\nb\""), s("ab"));
        assert_eq!(ok("u'abc'"), s("abc"));
        bad("'\\x4'");
        bad("'unterminated");
        bad("'a' b'b'");
        bad("f'abc'");
        bad("b'é'");
        assert_eq!(ok(r"b'\xff'"), LiteralValue::Bytes(vec![0xff]));
        assert_eq!(ok(r"rb'\n'"), LiteralValue::Bytes(vec![b'\\', b'n']));
        assert_eq!(ok(r"b'\u00e9'"), LiteralValue::Bytes(b"\\u00e9".to_vec()));
    }

    #[test]
    fn named_unicode_escapes_match_python_lookup() {
        assert_eq!(ok(r"'\N{LATIN SMALL LETTER A}'"), s("a"));
        assert_eq!(ok(r"'\N{latin small letter a}'"), s("a"));
        assert_eq!(ok(r"'\N{Latin Small Letter A}'"), s("a"));
        assert_eq!(ok(r"'\N{SNOWMAN}'"), s("☃"));
        assert_eq!(ok(r"'\N{SPACE}'"), s(" "));
        assert_eq!(ok(r"'\N{LF}'"), s("\n"));
        assert_eq!(ok(r"'\N{CJK UNIFIED IDEOGRAPH-4E2D}'"), s("中"));
        assert_eq!(ok(r"'\N{CJK UNIFIED IDEOGRAPH-4e2d}'"), s("中"));
        assert_eq!(ok(r"'\N{HANGUL SYLLABLE GA}'"), s("가"));
        assert_eq!(ok(r"'\N{TANGUT COMPONENT-001}'"), s("\u{18800}"));
        assert_eq!(
            ok(r"b'\N{LATIN SMALL LETTER A}'"),
            LiteralValue::Bytes(b"\\N{LATIN SMALL LETTER A}".to_vec())
        );
        for src in [
            r"'\N{LATIN_SMALL_LETTER_A}'",
            r"'\N{NO SUCH NAME}'",
            r"'\N{}'",
            r"'\N{LATIN SMALL LETTER A'",
            r"'\N{ LATIN SMALL LETTER A}'",
            r"'\N{LATIN SMALL LETTER A }'",
            r"'\N{LATIN  SMALL  LETTER  A}'",
            r"'\N{LATIN-SMALL-LETTER-A}'",
            r"'\N{CJK UNIFIED IDEOGRAPH-FFFF}'",
            r"'\N{CJK UNIFIED IDEOGRAPH-04E2D}'",
            r"'\N{TANGUT COMPONENT-1}'",
            r"'\N'",
            r"'\Nx'",
        ] {
            bad(src);
        }
    }

    #[test]
    fn numbers_match_python_forms() {
        assert_eq!(ok("42"), LiteralValue::Int(42));
        assert_eq!(ok("0xFF"), LiteralValue::Int(255));
        assert_eq!(ok("0x_FF"), LiteralValue::Int(255));
        assert_eq!(ok("0o17"), LiteralValue::Int(15));
        assert_eq!(ok("0b101"), LiteralValue::Int(5));
        assert_eq!(ok("1_000"), LiteralValue::Int(1000));
        assert_eq!(ok("00"), LiteralValue::Int(0));
        assert_eq!(ok("1.5"), LiteralValue::Float(1.5));
        assert_eq!(ok("1."), LiteralValue::Float(1.0));
        assert_eq!(ok(".5"), LiteralValue::Float(0.5));
        assert_eq!(ok("1e5"), LiteralValue::Float(100000.0));
        assert_eq!(ok("01.5"), LiteralValue::Float(1.5));
        assert_eq!(ok("1e400"), LiteralValue::Float(f64::INFINITY));
        bad("01");
        bad("1__000");
        bad("0o8");
        bad("0x");
        bad("1e");
        bad("1.5.5");
    }

    #[test]
    fn unary_and_complex_follow_literal_eval() {
        assert_eq!(ok("-5"), LiteralValue::Int(-5));
        assert_eq!(ok("+5"), LiteralValue::Int(5));
        assert_eq!(ok("-(5)"), LiteralValue::Int(-5));
        assert_eq!(ok("-0.5"), LiteralValue::Float(-0.5));
        assert_eq!(ok("1+2j"), LiteralValue::Complex(1.0, 2.0));
        assert_eq!(ok("-1-2j"), LiteralValue::Complex(-1.0, -2.0));
        assert_eq!(ok("1+(2j)"), LiteralValue::Complex(1.0, 2.0));
        assert_eq!(ok("2j"), LiteralValue::Complex(0.0, 2.0));
        assert_eq!(ok("-2j"), LiteralValue::Complex(-0.0, -2.0));
        bad("-True");
        bad("+True");
        bad("--5");
        bad("1+2");
        bad("2j+1");
        bad("2j+3j");
        bad("1 + -2j");
        bad("-(1+2j)");
        bad("~1");
        bad("-'a'");
    }

    #[test]
    fn names_and_expressions_are_rejected() {
        assert_eq!(ok("True"), LiteralValue::Bool(true));
        assert_eq!(ok("False"), LiteralValue::Bool(false));
        assert_eq!(ok("None"), LiteralValue::None);
        assert_eq!(ok("..."), LiteralValue::Ellipsis);
        bad("some_var");
        bad("len([1])");
        bad("a.b");
        bad("[x for x in y]");
        bad("[1, *x]");
        bad("{**x}");
        bad("1; 2");
    }

    #[test]
    fn containers_and_duplicate_keys() {
        assert_eq!(
            ok("[1, 2, 3]"),
            LiteralValue::List(vec![
                LiteralValue::Int(1),
                LiteralValue::Int(2),
                LiteralValue::Int(3)
            ])
        );
        assert_eq!(ok("(1)"), LiteralValue::Int(1));
        assert_eq!(ok("(1,)"), LiteralValue::Tuple(vec![LiteralValue::Int(1)]));
        assert_eq!(ok("()"), LiteralValue::Tuple(vec![]));
        assert_eq!(ok("{}"), LiteralValue::Dict(vec![]));
        assert_eq!(
            ok("{1: 2, 1: 3}"),
            LiteralValue::Dict(vec![(LiteralValue::Int(1), LiteralValue::Int(3))])
        );
        assert_eq!(
            ok("{True: 1, 1: 2}"),
            LiteralValue::Dict(vec![(LiteralValue::Bool(true), LiteralValue::Int(2))])
        );
        assert_eq!(
            ok("{1, 1, 2.0, 1}"),
            LiteralValue::Set(vec![LiteralValue::Int(1), LiteralValue::Float(2.0)])
        );
        assert_eq!(
            ok(r#"{"items": [1, {"nested": True}], "t": (1, 2)}"#).dict_get_str("t"),
            Some(&LiteralValue::Tuple(vec![
                LiteralValue::Int(1),
                LiteralValue::Int(2)
            ]))
        );
        bad("{[1]: 2}");
        bad("{[1]}");
    }

    #[test]
    fn float_repr_matches_python() {
        let cases: [(f64, &str); 14] = [
            (1.0, "1.0"),
            (100.0, "100.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e20, "1e+20"),
            (1.5e16, "1.5e+16"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (2.5e-10, "2.5e-10"),
            (0.1, "0.1"),
            (123456789.12345679, "123456789.12345679"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (f64::INFINITY, "inf"),
        ];
        for (value, want) in cases {
            assert_eq!(py_float_repr(value), want, "value {value}");
        }
        assert_eq!(py_float_repr(5e-324), "5e-324");
        assert_eq!(
            py_float_repr(1.7976931348623157e308),
            "1.7976931348623157e+308"
        );
    }

    #[test]
    fn python_str_and_repr_spellings() {
        assert_eq!(py_complex_str(1.0, 2.0), "(1+2j)");
        assert_eq!(py_complex_str(0.0, 2.0), "2j");
        assert_eq!(py_complex_str(1.0, 0.0), "(1+0j)");
        assert_eq!(py_complex_str(-0.0, -2.0), "(-0-2j)");
        assert_eq!(py_complex_str(0.0, -0.0), "-0j");
        assert_eq!(py_complex_str(1e16, 2.0), "(1e+16+2j)");
        assert_eq!(
            ok("[1, 'a', True, None, 2.5]").to_python_string(),
            "[1, 'a', True, None, 2.5]"
        );
        assert_eq!(
            ok("{'x': [1, {'y': 2}]}").to_python_string(),
            "{'x': [1, {'y': 2}]}"
        );
        assert_eq!(ok("(1,)").to_python_string(), "(1,)");
        assert_eq!(LiteralValue::Set(vec![]).to_python_string(), "set()");
        bad("set()");
        assert_eq!(ok("b'ab'").to_python_string(), "b'ab'");
        assert_eq!(py_repr_str("a'b"), "\"a'b\"");
        assert_eq!(py_repr_str("a\"b"), "'a\"b'");
        assert_eq!(py_repr_str("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_repr_str("a\nb"), "'a\\nb'");
    }
}
