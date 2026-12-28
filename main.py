#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════
  Over Caul Pro 11.0 — All-in-One Edition
═══════════════════════════════════════════════════════════════════════
لغة البرمجة الجامعة العربية.
Rust core + C++ SIMD + Python glue — كل شيء في ملف واحد.

التشغيل:
  python overcaul_all_in_one.py          ← demo
  python overcaul_all_in_one.py file.oc  ← ملف
  python overcaul_all_in_one.py --repl   ← REPL
  python overcaul_all_in_one.py --build  ← بناء فقط

المرة الأولى: يبني Rust core (3-5 دقائق).
المرات التالية: يشغّل مباشرة (< 1 ثانية).
═══════════════════════════════════════════════════════════════════════
"""
import os, sys, json, re, time, shutil, subprocess, tempfile, threading, textwrap, pathlib, urllib.request, urllib.error, io, contextlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = pathlib.Path(__file__).parent
CORE_DIR = HERE / "overcaul_core"

# ═══════════════════════════════════════════════════════════════════
#              EMBEDDED RUST + C++ SOURCES
# ═══════════════════════════════════════════════════════════════════

CARGO_TOML = r'''[package]
name = "overcaul_core"
version = "0.1.0"
edition = "2021"

[lib]
name = "overcaul_core"
crate-type = ["cdylib"]

[dependencies]
pyo3 = { version = "0.22", features = ["extension-module"] }

[build-dependencies]
cc = "1.0"

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
strip = true
'''

PYPROJECT_TOML = r'''[build-system]
requires = ["maturin>=1.5,<2.0"]
build-backend = "maturin"

[project]
name = "overcaul-core"
version = "0.1.0"
requires-python = ">=3.8"

[tool.maturin]
module-name = "overcaul_core"
features = ["pyo3/extension-module"]
'''

BUILD_RS = r'''fn main() {
    cc::Build::new()
        .cpp(true)
        .opt_level(3)
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-mavx2")
        .flag_if_supported("-mfma")
        .file("native/simd.cpp")
        .include("native")
        .compile("simd");
    println!("cargo:rerun-if-changed=native/simd.cpp");
}
'''

SIMD_H = r'''#pragma once
#include <cstddef>
extern "C" {
    double sum_squares_f64(const double* data, size_t len);
    double dot_product_f64(const double* a, const double* b, size_t len);
    void add_vec_f64(const double* a, const double* b, double* out, size_t len);
    void mul_vec_f64(const double* a, const double* b, double* out, size_t len);
    double sum_f64(const double* data, size_t len);
    double max_f64(const double* data, size_t len);
    double min_f64(const double* data, size_t len);
}
'''

SIMD_CPP = r'''#include "simd.h"
#ifdef __AVX2__
#include <immintrin.h>
static inline double hsum(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
#endif
extern "C" double sum_squares_f64(const double* d, size_t n) {
    double t = 0.0;
#ifdef __AVX2__
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(d + i);
        t += hsum(_mm256_mul_pd(v, v));
    }
    for (; i < n; ++i) t += d[i] * d[i];
#else
    for (size_t i = 0; i < n; ++i) t += d[i] * d[i];
#endif
    return t;
}
extern "C" double dot_product_f64(const double* a, const double* b, size_t n) {
    double t = 0.0;
#ifdef __AVX2__
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        t += hsum(_mm256_mul_pd(va, vb));
    }
    for (; i < n; ++i) t += a[i] * b[i];
#else
    for (size_t i = 0; i < n; ++i) t += a[i] * b[i];
#endif
    return t;
}
extern "C" void add_vec_f64(const double* a, const double* b, double* o, size_t n) {
#ifdef __AVX2__
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(o + i, _mm256_add_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
    }
    for (; i < n; ++i) o[i] = a[i] + b[i];
#else
    for (size_t i = 0; i < n; ++i) o[i] = a[i] + b[i];
#endif
}
extern "C" void mul_vec_f64(const double* a, const double* b, double* o, size_t n) {
#ifdef __AVX2__
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(o + i, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
    }
    for (; i < n; ++i) o[i] = a[i] * b[i];
#else
    for (size_t i = 0; i < n; ++i) o[i] = a[i] * b[i];
#endif
}
extern "C" double sum_f64(const double* d, size_t n) {
    double t = 0.0;
#ifdef __AVX2__
    size_t i = 0;
    for (; i + 4 <= n; i += 4) t += hsum(_mm256_loadu_pd(d + i));
    for (; i < n; ++i) t += d[i];
#else
    for (size_t i = 0; i < n; ++i) t += d[i];
#endif
    return t;
}
extern "C" double max_f64(const double* d, size_t n) {
    if (!n) return 0.0;
    double m = d[0];
    for (size_t i = 1; i < n; ++i) if (d[i] > m) m = d[i];
    return m;
}
extern "C" double min_f64(const double* d, size_t n) {
    if (!n) return 0.0;
    double m = d[0];
    for (size_t i = 1; i < n; ++i) if (d[i] < m) m = d[i];
    return m;
}
'''

LEXER_RS = r'''#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Int(i64), Float(f64), Str(String), Ident(String),
    Plus, Minus, Star, Slash, SlashSlash, Percent, StarStar,
    Eq, EqEq, BangEq, Lt, Gt, Le, Ge,
    PlusEq, MinusEq, StarEq, SlashEq, PercentEq, StarStarEq,
    LParen, RParen, LBracket, RBracket, LBrace, RBrace,
    Comma, Colon, Dot, QQ, QQEq, Pipe,
    KwPrint, KwIf, KwElif, KwElse, KwWhile, KwFor, KwIn, KwFunc,
    KwClass, KwRet, KwBrk, KwCnt, KwTrue, KwFalse, KwNull,
    KwTry, KwExc, KwFin, KwWith, KwMatch, KwCase, KwLam, KwImp,
    KwAnd, KwOr, KwNot, KwAs,
    NL, Ind, Ded, Eof,
}
pub struct Lexer { s: Vec<char>, i: usize, inds: Vec<usize>, out: Vec<Tok> }
impl Lexer {
    pub fn new(src: &str) -> Self {
        Self { s: src.chars().collect(), i: 0, inds: vec![0], out: Vec::new() }
    }
    pub fn run(mut self) -> Result<Vec<Tok>, String> {
        while self.i < self.s.len() {
            let ind = self.skip_ws();
            if self.i >= self.s.len() { break; }
            let c = self.s[self.i];
            if c == '\n' { self.i += 1; continue; }
            if c == '#' || (c == '/' && self.peek(1) == Some('/')) {
                while self.i < self.s.len() && self.s[self.i] != '\n' { self.i += 1; }
                if self.i < self.s.len() { self.i += 1; }
                continue;
            }
            self.apply_ind(ind);
            self.line()?;
        }
        while self.inds.len() > 1 { self.inds.pop(); self.out.push(Tok::Ded); }
        self.out.push(Tok::Eof);
        Ok(self.out)
    }
    fn peek(&self, n: usize) -> Option<char> { self.s.get(self.i + n).copied() }
    fn skip_ws(&mut self) -> usize {
        let mut n = 0;
        while self.i < self.s.len() {
            match self.s[self.i] {
                ' ' => { n += 1; self.i += 1; }
                '\t' => { n += 4; self.i += 1; }
                '\r' => { self.i += 1; }
                _ => break,
            }
        }
        n
    }
    fn apply_ind(&mut self, ind: usize) {
        let cur = *self.inds.last().unwrap();
        if ind > cur {
            self.inds.push(ind);
            if !self.out.is_empty() { self.out.push(Tok::Ind); }
        } else if ind < cur {
            while ind < *self.inds.last().unwrap() {
                self.inds.pop();
                self.out.push(Tok::Ded);
            }
        }
    }
    fn line(&mut self) -> Result<(), String> {
        while self.i < self.s.len() && self.s[self.i] != '\n' {
            let c = self.s[self.i];
            match c {
                ' ' | '\t' | '\r' => { self.i += 1; }
                '#' => { while self.i < self.s.len() && self.s[self.i] != '\n' { self.i += 1; } }
                '/' if self.peek(1) == Some('/') => { while self.i < self.s.len() && self.s[self.i] != '\n' { self.i += 1; } }
                ';' => { self.i += 1; self.out.push(Tok::NL); }
                '"' | '\'' => self.str(c)?,
                '0'..='9' => self.num(),
                c if is_id_start(c) => self.ident(),
                _ => self.op()?,
            }
        }
        if self.i < self.s.len() && self.s[self.i] == '\n' { self.i += 1; self.out.push(Tok::NL); }
        Ok(())
    }
    fn str(&mut self, q: char) -> Result<(), String> {
        self.i += 1;
        let mut buf = String::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == '\\' && self.i + 1 < self.s.len() {
                let n = self.s[self.i + 1];
                buf.push(match n { 'n'=>'\n', 't'=>'\t', 'r'=>'\r', '\\'=>'\\', '"'=>'"', '\''=>'\'', _=>n });
                self.i += 2; continue;
            }
            if c == q { self.i += 1; self.out.push(Tok::Str(buf)); return Ok(()); }
            buf.push(c); self.i += 1;
        }
        Err("unterminated string".into())
    }
    fn num(&mut self) {
        let start = self.i;
        if self.s[self.i] == '0' && self.i + 1 < self.s.len() {
            match self.s[self.i + 1] {
                'x'|'X' => {
                    self.i += 2; let ns = self.i;
                    while self.i < self.s.len() && self.s[self.i].is_ascii_hexdigit() { self.i += 1; }
                    let s: String = self.s[ns..self.i].iter().collect();
                    if let Ok(n) = i64::from_str_radix(&s, 16) { self.out.push(Tok::Int(n)); }
                    return;
                }
                'b'|'B' => {
                    self.i += 2; let ns = self.i;
                    while self.i < self.s.len() && matches!(self.s[self.i], '0'|'1') { self.i += 1; }
                    let s: String = self.s[ns..self.i].iter().collect();
                    if let Ok(n) = i64::from_str_radix(&s, 2) { self.out.push(Tok::Int(n)); }
                    return;
                }
                'o'|'O' => {
                    self.i += 2; let ns = self.i;
                    while self.i < self.s.len() && matches!(self.s[self.i], '0'..='7') { self.i += 1; }
                    let s: String = self.s[ns..self.i].iter().collect();
                    if let Ok(n) = i64::from_str_radix(&s, 8) { self.out.push(Tok::Int(n)); }
                    return;
                }
                _ => {}
            }
        }
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        let mut is_f = false;
        if self.i < self.s.len() && self.s[self.i] == '.' && self.i + 1 < self.s.len() && self.s[self.i + 1].is_ascii_digit() {
            is_f = true; self.i += 1;
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        }
        let s: String = self.s[start..self.i].iter().collect();
        if is_f { self.out.push(Tok::Float(s.parse().unwrap_or(0.0))); }
        else { self.out.push(Tok::Int(s.parse().unwrap_or(0))); }
    }
    fn ident(&mut self) {
        let start = self.i;
        while self.i < self.s.len() && is_id_cont(self.s[self.i]) { self.i += 1; }
        let s: String = self.s[start..self.i].iter().collect();
        let t = match s.as_str() {
            "print"|"echo"|"اطبع"|"اظهر" => Tok::KwPrint,
            "if"|"when"|"اذا"|"إذا" => Tok::KwIf,
            "elif"|"والا_اذا" => Tok::KwElif,
            "else"|"والا" => Tok::KwElse,
            "while"|"طالما"|"بينما" => Tok::KwWhile,
            "for"|"لكل" => Tok::KwFor,
            "in"|"في" => Tok::KwIn,
            "func"|"دالة"|"داله"|"def" => Tok::KwFunc,
            "class"|"صنف"|"فئة" => Tok::KwClass,
            "return"|"ارجع"|"أرجع" => Tok::KwRet,
            "break"|"اوقف"|"اكسر" => Tok::KwBrk,
            "continue"|"استمر"|"تخطى" => Tok::KwCnt,
            "true"|"صح"|"صحيح"|"نعم" => Tok::KwTrue,
            "false"|"خطأ"|"لا" => Tok::KwFalse,
            "null"|"none"|"nil"|"عدم"|"لا_شيء" => Tok::KwNull,
            "try"|"حاول" => Tok::KwTry,
            "except"|"التقط"|"امسك" => Tok::KwExc,
            "finally"|"اخيرا" => Tok::KwFin,
            "with"|"مع" => Tok::KwWith,
            "match"|"طابق" => Tok::KwMatch,
            "case"|"حالة" => Tok::KwCase,
            "lambda"|"لامدا" => Tok::KwLam,
            "import"|"استورد" => Tok::KwImp,
            "and"|"و" => Tok::KwAnd,
            "or"|"او"|"أو" => Tok::KwOr,
            "not"|"ليس" => Tok::KwNot,
            "as"|"كـ" => Tok::KwAs,
            _ => Tok::Ident(s),
        };
        self.out.push(t);
    }
    fn op(&mut self) -> Result<(), String> {
        let c = self.s[self.i];
        let two: String = self.s[self.i..self.s.len().min(self.i + 2)].iter().collect();
        let tok = match two.as_str() {
            "==" => { self.i += 2; Tok::EqEq }
            "!=" => { self.i += 2; Tok::BangEq }
            "<=" => { self.i += 2; Tok::Le }
            ">=" => { self.i += 2; Tok::Ge }
            "+=" => { self.i += 2; Tok::PlusEq }
            "-=" => { self.i += 2; Tok::MinusEq }
            "*=" => { self.i += 2; Tok::StarEq }
            "/=" => { self.i += 2; Tok::SlashEq }
            "%=" => { self.i += 2; Tok::PercentEq }
            "//" => { self.i += 2; Tok::SlashSlash }
            "**" => { self.i += 2; Tok::StarStar }
            "??" => {
                if self.peek(2) == Some('=') { self.i += 3; Tok::QQEq }
                else { self.i += 2; Tok::QQ }
            }
            _ => {
                self.i += 1;
                match c {
                    '+' => Tok::Plus, '-' => Tok::Minus, '*' => Tok::Star,
                    '/' => Tok::Slash, '%' => Tok::Percent, '=' => Tok::Eq,
                    '<' => Tok::Lt, '>' => Tok::Gt,
                    '(' => Tok::LParen, ')' => Tok::RParen,
                    '[' => Tok::LBracket, ']' => Tok::RBracket,
                    '{' => Tok::LBrace, '}' => Tok::RBrace,
                    ',' => Tok::Comma, ':' => Tok::Colon, '.' => Tok::Dot,
                    '|' => Tok::Pipe,
                    _ => return Err(format!("unknown char {:?}", c)),
                }
            }
        };
        self.out.push(tok);
        Ok(())
    }
}
pub fn is_id_start(c: char) -> bool { c.is_alphabetic() || c == '_' }
pub fn is_id_cont(c: char) -> bool { c.is_alphanumeric() || c == '_' }
'''

AST_RS = r'''#[derive(Debug, Clone)]
pub enum Stmt {
    Expr(Expr), Assign(String, Expr), AugAssign(String, BinOp, Expr),
    MultiAssign(Vec<String>, Vec<Expr>), NullCoalesceAssign(String, Expr),
    AttrAssign(Expr, String, Expr),
    If(Expr, Vec<Stmt>, Vec<(Expr, Vec<Stmt>)>, Option<Vec<Stmt>>),
    While(Expr, Vec<Stmt>), For(String, Expr, Vec<Stmt>),
    FuncDef(String, Vec<String>, Vec<Stmt>),
    ClassDef(String, Vec<String>, Vec<ClassMember>),
    Return(Option<Expr>), Break, Continue,
    Try(Vec<Stmt>, Vec<(Option<String>, Vec<Stmt>)>, Option<Vec<Stmt>>),
    With(Expr, Option<String>, Vec<Stmt>),
    Match(Expr, Vec<MatchCase>), Import(String),
}
#[derive(Debug, Clone)]
pub struct MatchCase { pub patterns: Vec<Pattern>, pub guard: Option<Expr>, pub body: Vec<Stmt> }
#[derive(Debug, Clone)]
pub enum ClassMember { Method(String, Vec<String>, Vec<Stmt>), Attr(String, Expr) }
#[derive(Debug, Clone)]
pub enum Pattern { Wild, Var(String), Lit(Expr), Tuple(Vec<Pattern>) }
#[derive(Debug, Clone)]
pub enum Expr {
    Int(i64), Float(f64), Str(String), Bool(bool), Null, Var(String),
    BinOp(BinOp, Box<Expr>, Box<Expr>), UnOp(UnOp, Box<Expr>),
    Call(Box<Expr>, Vec<Expr>), Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    List(Vec<Expr>), Dict(Vec<(Expr, Expr)>), Set(Vec<Expr>), Tuple(Vec<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    NullCoalesce(Box<Expr>, Box<Expr>),
    Comp(Box<Expr>, Vec<CompClause>, bool),
    Lambda(Vec<String>, Box<Expr>),
}
#[derive(Debug, Clone)]
pub struct CompClause { pub var: String, pub iter: Expr, pub cond: Option<Expr> }
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp { Add, Sub, Mul, Div, FloorDiv, Mod, Pow, Eq, Ne, Lt, Gt, Le, Ge, And, Or, In, NotIn }
#[derive(Debug, Clone, Copy)]
pub enum UnOp { Neg, Pos, Not }
'''

VALUE_RS = r'''use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::cell::RefCell;
use crate::ast::Stmt;
use crate::env::Env;
#[derive(Clone, Debug)]
pub enum Value {
    Int(i64), Float(f64), Str(String), Bool(bool), Null,
    List(Vec<Value>), Dict(HashMap<String, Value>), Set(HashSet<String>),
    Tuple(Vec<Value>), Func(Rc<FuncDef>), Class(Rc<ClassDef>),
    Instance(Rc<RefCell<Instance>>),
}
#[derive(Debug)]
pub struct FuncDef { pub params: Vec<String>, pub body: Vec<Stmt>, pub closure: Rc<RefCell<Env>> }
#[derive(Debug)]
pub struct ClassDef {
    pub name: String, pub parents: Vec<Rc<ClassDef>>,
    pub methods: HashMap<String, Rc<FuncDef>>, pub attrs: HashMap<String, Value>,
}
#[derive(Debug)]
pub struct Instance { pub class: Rc<ClassDef>, pub attrs: HashMap<String, Value> }
impl Value {
    pub fn truthy(&self) -> bool {
        match self {
            Value::Bool(b) => *b, Value::Int(n) => *n != 0, Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(), Value::Null => false,
            Value::List(l) => !l.is_empty(), Value::Dict(d) => !d.is_empty(),
            Value::Set(s) => !s.is_empty(), Value::Tuple(t) => !t.is_empty(),
            _ => true,
        }
    }
    pub fn to_string(&self) -> String {
        match self {
            Value::Int(n) => n.to_string(),
            Value::Float(f) => if f.fract() == 0.0 { format!("{:.1}", f) } else { format!("{}", f) },
            Value::Str(s) => s.clone(),
            Value::Bool(b) => if *b { "true".into() } else { "false".into() },
            Value::Null => "null".into(),
            Value::List(l) => format!("[{}]", l.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
            Value::Dict(d) => {
                let mut items: Vec<_> = d.iter().collect();
                items.sort_by(|a, b| a.0.cmp(b.0));
                format!("{{{}}}", items.iter().map(|(k, v)| format!("\"{}\": {}", k, v.to_string())).collect::<Vec<_>>().join(", "))
            }
            Value::Set(s) => {
                let mut items: Vec<_> = s.iter().collect();
                items.sort();
                format!("{{{}}}", items.iter().map(|x| format!("\"{}\"", x)).collect::<Vec<_>>().join(", "))
            }
            Value::Tuple(t) => format!("({})", t.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
            Value::Func(_) => "<function>".into(),
            Value::Class(c) => format!("<class {}>", c.name),
            Value::Instance(i) => format!("<{} instance>", i.borrow().class.name),
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(n) => Some(*n as f64), Value::Float(f) => Some(*f),
            Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }), _ => None,
        }
    }
    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            Value::Int(n) => Ok(*n), Value::Float(f) => Ok(*f as i64),
            Value::Bool(b) => Ok(if *b { 1 } else { 0 }),
            _ => Err(format!("expected number, got {:?}", self)),
        }
    }
}
'''

ENV_RS = r'''use std::collections::HashMap;
use std::rc::Rc;
use std::cell::RefCell;
use crate::value::Value;
pub struct Env { pub vars: HashMap<String, Value>, pub parent: Option<Rc<RefCell<Env>>> }
impl Env {
    pub fn new() -> Self { Self { vars: HashMap::new(), parent: None } }
    pub fn with_parent(p: Rc<RefCell<Env>>) -> Self { Self { vars: HashMap::new(), parent: Some(p) } }
    pub fn lookup(&self, name: &str) -> Option<Value> {
        if let Some(v) = self.vars.get(name) { return Some(v.clone()); }
        if let Some(p) = &self.parent { return p.borrow().lookup(name); }
        None
    }
    pub fn assign(&mut self, name: String, value: Value) { self.vars.insert(name, value); }
    pub fn define(&mut self, name: String, value: Value) { self.vars.insert(name, value); }
}
'''

DETECT_RS = r'''pub fn detect_lang(code: &str) -> Option<&'static str> {
    for pat in ["console.log(", "console.error(", "require('fs')", "module.exports"] {
        if code.contains(pat) { return Some("js"); }
    }
    if code.lines().any(|l| { let t = l.trim_start(); (t.starts_with("const ") || t.starts_with("let ")) && t.contains('=') }) { return Some("js"); }
    for pat in ["#include <iostream>", "std::cout", "std::string", "std::vector"] {
        if code.contains(pat) { return Some("cpp"); }
    }
    if code.contains("#include <stdio.h>") || code.contains("printf(") { return Some("c"); }
    if code.lines().any(|l| l.trim_start().starts_with("fn ")) || code.contains("println!(") { return Some("rust"); }
    if code.lines().any(|l| l.trim_start().starts_with("package main")) { return Some("go"); }
    if code.contains("<?php") { return Some("php"); }
    if code.lines().any(|l| l.trim_start().starts_with("puts ")) { return Some("ruby"); }
    if code.lines().any(|l| l.trim_start().starts_with("def ")) { return Some("python"); }
    if code.contains("print(") { return Some("python"); }
    None
}
'''

SPLIT_RS = r'''pub fn split_smart_impl(text: &str, delim: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth: i32 = 0;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for c in text.chars() {
        if let Some(q) = quote {
            cur.push(c);
            if c == q && !esc { quote = None; }
            esc = c == '\\' && !esc;
        } else if c == '"' || c == '\'' { quote = Some(c); cur.push(c); esc = false; }
        else if c == '(' || c == '[' || c == '{' { depth += 1; cur.push(c); esc = false; }
        else if c == ')' || c == ']' || c == '}' { depth -= 1; cur.push(c); esc = false; }
        else if c == delim && depth == 0 { parts.push(cur.trim().to_string()); cur = String::new(); esc = false; }
        else { cur.push(c); esc = c == '\\' && !esc; }
    }
    if !cur.is_empty() { parts.push(cur.trim().to_string()); }
    parts
}
pub fn split_args_impl(text: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut depth: i32 = 0;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for c in text.chars() {
        if let Some(q) = quote {
            cur.push(c);
            if c == q && !esc { quote = None; }
            esc = c == '\\' && !esc;
        } else if c == '"' || c == '\'' { quote = Some(c); cur.push(c); esc = false; }
        else if c == '(' || c == '[' || c == '{' { depth += 1; cur.push(c); esc = false; }
        else if c == ')' || c == ']' || c == '}' { depth -= 1; cur.push(c); esc = false; }
        else if (c == ' ' || c == '\t') && depth == 0 {
            if !cur.is_empty() { toks.push(cur.clone()); cur.clear(); }
            esc = false;
        } else { cur.push(c); esc = c == '\\' && !esc; }
    }
    if !cur.is_empty() { toks.push(cur); }
    toks
}
pub fn find_op_impl(expr: &str, op: &str) -> i32 {
    let chars: Vec<char> = expr.chars().collect();
    let op_chars: Vec<char> = op.chars().collect();
    let mut depth: i32 = 0;
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut i = 0;
    while i + op_chars.len() <= chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == q && !esc { quote = None; }
            esc = c == '\\' && !esc;
            i += 1; continue;
        }
        match c {
            '"' | '\'' => { quote = Some(c); esc = false; i += 1; continue; }
            '(' | '[' | '{' => { depth += 1; i += 1; continue; }
            ')' | ']' | '}' => { depth -= 1; i += 1; continue; }
            _ => {}
        }
        if depth == 0 {
            let mut matched = true;
            for (k, &oc) in op_chars.iter().enumerate() {
                if chars[i + k] != oc { matched = false; break; }
            }
            if matched { return i as i32; }
        }
        i += 1;
    }
    -1
}
pub fn strip_comment_impl(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == q && !esc { quote = None; }
            esc = c == '\\' && !esc;
            i += 1; continue;
        }
        if c == '"' || c == '\'' { quote = Some(c); esc = false; i += 1; continue; }
        if c == '#' { return chars[..i].iter().collect::<String>().trim_end().to_string(); }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            return chars[..i].iter().collect::<String>().trim_end().to_string();
        }
        i += 1;
    }
    line.to_string()
}
pub fn split_nc_impl(expr: &str) -> (String, Option<String>) {
    let chars: Vec<char> = expr.chars().collect();
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut i = 0;
    while i + 1 < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == q && !esc { quote = None; }
            esc = c == '\\' && !esc;
            i += 1; continue;
        }
        if c == '"' || c == '\'' { quote = Some(c); esc = false; i += 1; continue; }
        if c == '?' && chars[i + 1] == '?' {
            let left: String = chars[..i].iter().collect();
            let right: String = chars[i + 2..].iter().collect();
            return (left, Some(right));
        }
        i += 1;
    }
    (expr.to_string(), None)
}
'''

PARSER_RS = r'''use crate::ast::*;
use crate::lexer::Tok;
pub struct Parser { toks: Vec<Tok>, pos: usize }
impl Parser {
    pub fn new(toks: Vec<Tok>) -> Self { Self { toks, pos: 0 } }
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn peek_at(&self, n: usize) -> Option<&Tok> { self.toks.get(self.pos + n) }
    fn skip_nl(&mut self) { while matches!(self.peek(), Some(Tok::NL)) { self.pos += 1; } }
    fn expect(&mut self, want: Tok) -> Result<(), String> {
        if self.peek() == Some(&want) { self.pos += 1; Ok(()) }
        else { Err(format!("expected {:?}, got {:?}", want, self.peek())) }
    }
    fn expect_ident(&mut self) -> Result<String, String> {
        match self.peek().cloned() {
            Some(Tok::Ident(s)) => { self.pos += 1; Ok(s) }
            t => Err(format!("expected ident, got {:?}", t)),
        }
    }
    fn at_end(&self) -> bool { matches!(self.peek(), Some(Tok::Eof) | None) }
    pub fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        self.skip_nl();
        while !self.at_end() { stmts.push(self.parse_stmt()?); self.skip_nl(); }
        Ok(stmts)
    }
    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        self.skip_nl();
        match self.peek().cloned() {
            Some(Tok::KwIf) => self.parse_if(),
            Some(Tok::KwWhile) => self.parse_while(),
            Some(Tok::KwFor) => self.parse_for(),
            Some(Tok::KwFunc) => self.parse_func(),
            Some(Tok::KwClass) => self.parse_class(),
            Some(Tok::KwTry) => self.parse_try(),
            Some(Tok::KwWith) => self.parse_with(),
            Some(Tok::KwMatch) => self.parse_match(),
            Some(Tok::KwRet) => {
                self.pos += 1;
                let v = if matches!(self.peek(), Some(Tok::NL)|Some(Tok::Eof)|Some(Tok::Ded)|None) { None } else { Some(self.parse_expr()?) };
                Ok(Stmt::Return(v))
            }
            Some(Tok::KwBrk) => { self.pos += 1; Ok(Stmt::Break) }
            Some(Tok::KwCnt) => { self.pos += 1; Ok(Stmt::Continue) }
            Some(Tok::KwImp) => {
                self.pos += 1; let n = self.expect_ident()?;
                Ok(Stmt::Import(n))
            }
            Some(Tok::KwPrint) => {
                self.pos += 1;
                let mut args = Vec::new();
                if !matches!(self.peek(), Some(Tok::NL)|Some(Tok::Eof)|Some(Tok::Ded)|None) {
                    args.push(self.parse_expr()?);
                    while matches!(self.peek(), Some(Tok::Comma)) {
                        self.pos += 1; args.push(self.parse_expr()?);
                    }
                }
                Ok(Stmt::Expr(Expr::Call(Box::new(Expr::Var("__print__".into())), args)))
            }
            _ => self.parse_assign_or_expr(),
        }
    }
    fn parse_assign_or_expr(&mut self) -> Result<Stmt, String> {
        if let Some(Tok::Ident(name)) = self.peek().cloned() {
            match self.peek_at(1) {
                Some(Tok::Eq) => { self.pos += 2; return Ok(Stmt::Assign(name, self.parse_expr()?)); }
                Some(Tok::QQEq) => { self.pos += 2; return Ok(Stmt::NullCoalesceAssign(name, self.parse_expr()?)); }
                Some(Tok::PlusEq) => { self.pos += 2; return Ok(Stmt::AugAssign(name, BinOp::Add, self.parse_expr()?)); }
                Some(Tok::MinusEq) => { self.pos += 2; return Ok(Stmt::AugAssign(name, BinOp::Sub, self.parse_expr()?)); }
                Some(Tok::StarEq) => { self.pos += 2; return Ok(Stmt::AugAssign(name, BinOp::Mul, self.parse_expr()?)); }
                Some(Tok::SlashEq) => { self.pos += 2; return Ok(Stmt::AugAssign(name, BinOp::Div, self.parse_expr()?)); }
                Some(Tok::PercentEq) => { self.pos += 2; return Ok(Stmt::AugAssign(name, BinOp::Mod, self.parse_expr()?)); }
                Some(Tok::StarStarEq) => { self.pos += 2; return Ok(Stmt::AugAssign(name, BinOp::Pow, self.parse_expr()?)); }
                Some(Tok::Comma) => return self.parse_multi_assign(),
                _ => {}
            }
        }
        let expr = self.parse_expr()?;
        if matches!(self.peek(), Some(Tok::Eq)) {
            self.pos += 1;
            match expr {
                Expr::Attr(target, name) => {
                    let val = self.parse_expr()?;
                    return Ok(Stmt::AttrAssign(*target, name, val));
                }
                Expr::Var(name) => return Ok(Stmt::Assign(name, self.parse_expr()?)),
                _ => return Err("invalid assignment target".into()),
            }
        }
        Ok(Stmt::Expr(expr))
    }
    fn parse_multi_assign(&mut self) -> Result<Stmt, String> {
        let mut names = vec![];
        loop {
            match self.peek().cloned() {
                Some(Tok::Ident(n)) => {
                    names.push(n); self.pos += 1;
                    match self.peek() {
                        Some(Tok::Comma) => { self.pos += 1; }
                        Some(Tok::Eq) => {
                            self.pos += 1;
                            let exprs = self.parse_comma_exprs()?;
                            if exprs.len() != names.len() { return Err("multi-assign mismatch".into()); }
                            return Ok(Stmt::MultiAssign(names, exprs));
                        }
                        _ => return Err("expected , or = in multi-assign".into()),
                    }
                }
                _ => return Err("expected ident in multi-assign".into()),
            }
        }
    }
    fn parse_comma_exprs(&mut self) -> Result<Vec<Expr>, String> {
        let mut items = vec![self.parse_expr()?];
        while matches!(self.peek(), Some(Tok::Comma)) {
            self.pos += 1;
            if matches!(self.peek(), Some(Tok::NL)|Some(Tok::Eof)) { break; }
            items.push(self.parse_expr()?);
        }
        Ok(items)
    }
    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        if matches!(self.peek(), Some(Tok::NL)) {
            self.skip_nl();
            if matches!(self.peek(), Some(Tok::Ind)) {
                self.pos += 1;
                let mut stmts = Vec::new();
                self.skip_nl();
                while !matches!(self.peek(), Some(Tok::Ded)|Some(Tok::Eof)|None) {
                    stmts.push(self.parse_stmt()?);
                    self.skip_nl();
                }
                if matches!(self.peek(), Some(Tok::Ded)) { self.pos += 1; }
                return Ok(stmts);
            }
            return Ok(vec![]);
        }
        let stmt = self.parse_stmt()?;
        Ok(vec![stmt])
    }
    fn parse_if(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let cond = self.parse_expr()?;
        self.expect(Tok::Colon)?;
        let body = self.parse_block()?;
        let mut elifs = Vec::new();
        let mut eb = None;
        loop {
            self.skip_nl();
            match self.peek() {
                Some(Tok::KwElif) => {
                    self.pos += 1;
                    let c = self.parse_expr()?;
                    self.expect(Tok::Colon)?;
                    elifs.push((c, self.parse_block()?));
                }
                Some(Tok::KwElse) => {
                    self.pos += 1;
                    self.expect(Tok::Colon)?;
                    eb = Some(self.parse_block()?);
                    break;
                }
                _ => break,
            }
        }
        Ok(Stmt::If(cond, body, elifs, eb))
    }
    fn parse_while(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let cond = self.parse_expr()?;
        self.expect(Tok::Colon)?;
        Ok(Stmt::While(cond, self.parse_block()?))
    }
    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let var = self.expect_ident()?;
        self.expect(Tok::KwIn)?;
        let iter = self.parse_expr()?;
        self.expect(Tok::Colon)?;
        Ok(Stmt::For(var, iter, self.parse_block()?))
    }
    fn parse_func(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let name = self.expect_ident()?;
        self.expect(Tok::LParen)?;
        let mut params = Vec::new();
        if !matches!(self.peek(), Some(Tok::RParen)) {
            params.push(self.expect_ident()?);
            while matches!(self.peek(), Some(Tok::Comma)) {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RParen)) { break; }
                params.push(self.expect_ident()?);
            }
        }
        self.expect(Tok::RParen)?;
        self.expect(Tok::Colon)?;
        Ok(Stmt::FuncDef(name, params, self.parse_block()?))
    }
    fn parse_class(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let name = self.expect_ident()?;
        let mut parents = Vec::new();
        if matches!(self.peek(), Some(Tok::LParen)) {
            self.pos += 1;
            if !matches!(self.peek(), Some(Tok::RParen)) {
                parents.push(self.expect_ident()?);
                while matches!(self.peek(), Some(Tok::Comma)) {
                    self.pos += 1;
                    if matches!(self.peek(), Some(Tok::RParen)) { break; }
                    parents.push(self.expect_ident()?);
                }
            }
            self.expect(Tok::RParen)?;
        }
        self.expect(Tok::Colon)?;
        Ok(Stmt::ClassDef(name, parents, self.parse_class_block()?))
    }
    fn parse_class_block(&mut self) -> Result<Vec<ClassMember>, String> {
        self.skip_nl();
        self.expect(Tok::Ind)?;
        let mut members = Vec::new();
        self.skip_nl();
        while !matches!(self.peek(), Some(Tok::Ded)|Some(Tok::Eof)|None) {
            match self.peek().cloned() {
                Some(Tok::KwFunc) => {
                    self.pos += 1;
                    let mname = self.expect_ident()?;
                    self.expect(Tok::LParen)?;
                    let mut params = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        params.push(self.expect_ident()?);
                        while matches!(self.peek(), Some(Tok::Comma)) {
                            self.pos += 1;
                            if matches!(self.peek(), Some(Tok::RParen)) { break; }
                            params.push(self.expect_ident()?);
                        }
                    }
                    self.expect(Tok::RParen)?;
                    self.expect(Tok::Colon)?;
                    members.push(ClassMember::Method(mname, params, self.parse_block()?));
                }
                Some(Tok::Ident(name)) if self.peek_at(1) == Some(&Tok::Eq) => {
                    self.pos += 2;
                    members.push(ClassMember::Attr(name, self.parse_expr()?));
                }
                t => return Err(format!("unexpected in class: {:?}", t)),
            }
            self.skip_nl();
        }
        if matches!(self.peek(), Some(Tok::Ded)) { self.pos += 1; }
        Ok(members)
    }
    fn parse_try(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        self.expect(Tok::Colon)?;
        let tb = self.parse_block()?;
        let mut hs = Vec::new();
        let mut fb = None;
        loop {
            self.skip_nl();
            match self.peek() {
                Some(Tok::KwExc) => {
                    self.pos += 1;
                    let var = if let Some(Tok::Ident(_)) = self.peek() { Some(self.expect_ident()?) } else { None };
                    self.expect(Tok::Colon)?;
                    hs.push((var, self.parse_block()?));
                }
                Some(Tok::KwFin) => {
                    self.pos += 1;
                    self.expect(Tok::Colon)?;
                    fb = Some(self.parse_block()?);
                    break;
                }
                _ => break,
            }
        }
        Ok(Stmt::Try(tb, hs, fb))
    }
    fn parse_with(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let expr = self.parse_expr()?;
        let var = if matches!(self.peek(), Some(Tok::KwAs)) { self.pos += 1; Some(self.expect_ident()?) } else { None };
        self.expect(Tok::Colon)?;
        Ok(Stmt::With(expr, var, self.parse_block()?))
    }
    fn parse_match(&mut self) -> Result<Stmt, String> {
        self.pos += 1;
        let expr = self.parse_expr()?;
        self.expect(Tok::Colon)?;
        self.skip_nl();
        self.expect(Tok::Ind)?;
        let mut cases = Vec::new();
        self.skip_nl();
        while !matches!(self.peek(), Some(Tok::Ded)|Some(Tok::Eof)|None) {
            if !matches!(self.peek(), Some(Tok::KwCase)) { return Err("expected 'case'".into()); }
            self.pos += 1;
            let mut pats = vec![self.parse_pattern()?];
            while matches!(self.peek(), Some(Tok::Pipe)) { self.pos += 1; pats.push(self.parse_pattern()?); }
            let guard = if matches!(self.peek(), Some(Tok::KwIf)) { self.pos += 1; Some(self.parse_expr()?) } else { None };
            self.expect(Tok::Colon)?;
            cases.push(MatchCase { patterns: pats, guard, body: self.parse_block()? });
            self.skip_nl();
        }
        if matches!(self.peek(), Some(Tok::Ded)) { self.pos += 1; }
        Ok(Stmt::Match(expr, cases))
    }
    fn parse_pattern(&mut self) -> Result<Pattern, String> {
        match self.peek().cloned() {
            Some(Tok::Ident(s)) if s == "_" || s == "اي" || s == "أي" || s == "default" => { self.pos += 1; Ok(Pattern::Wild) }
            Some(Tok::Ident(s)) => { self.pos += 1; Ok(Pattern::Var(s)) }
            Some(Tok::Int(_))|Some(Tok::Float(_))|Some(Tok::Str(_)) => Ok(Pattern::Lit(self.parse_expr()?)),
            Some(Tok::LParen) => {
                self.pos += 1;
                let mut pats = vec![];
                if !matches!(self.peek(), Some(Tok::RParen)) {
                    pats.push(self.parse_pattern()?);
                    while matches!(self.peek(), Some(Tok::Comma)) {
                        self.pos += 1;
                        if matches!(self.peek(), Some(Tok::RParen)) { break; }
                        pats.push(self.parse_pattern()?);
                    }
                }
                self.expect(Tok::RParen)?;
                Ok(Pattern::Tuple(pats))
            }
            t => Err(format!("unexpected pattern: {:?}", t)),
        }
    }
    fn parse_expr(&mut self) -> Result<Expr, String> { self.parse_ternary() }
    fn parse_ternary(&mut self) -> Result<Expr, String> {
        let e = self.parse_nc()?;
        if matches!(self.peek(), Some(Tok::KwIf)) {
            let save = self.pos;
            self.pos += 1;
            if let Ok(cond) = self.parse_nc() {
                if matches!(self.peek(), Some(Tok::KwElse)) {
                    self.pos += 1;
                    let alt = self.parse_ternary()?;
                    return Ok(Expr::Ternary(Box::new(e), Box::new(cond), Box::new(alt)));
                }
            }
            self.pos = save;
        }
        Ok(e)
    }
    fn parse_nc(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_or()?;
        while matches!(self.peek(), Some(Tok::QQ)) {
            self.pos += 1;
            l = Expr::NullCoalesce(Box::new(l), Box::new(self.parse_or()?));
        }
        Ok(l)
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_and()?;
        while matches!(self.peek(), Some(Tok::KwOr)) {
            self.pos += 1;
            l = Expr::BinOp(BinOp::Or, Box::new(l), Box::new(self.parse_and()?));
        }
        Ok(l)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_not()?;
        while matches!(self.peek(), Some(Tok::KwAnd)) {
            self.pos += 1;
            l = Expr::BinOp(BinOp::And, Box::new(l), Box::new(self.parse_not()?));
        }
        Ok(l)
    }
    fn parse_not(&mut self) -> Result<Expr, String> {
        if matches!(self.peek(), Some(Tok::KwNot)) {
            self.pos += 1;
            return Ok(Expr::UnOp(UnOp::Not, Box::new(self.parse_not()?)));
        }
        self.parse_cmp()
    }
    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(Tok::EqEq) => BinOp::Eq,
                Some(Tok::BangEq) => BinOp::Ne,
                Some(Tok::Lt) => BinOp::Lt,
                Some(Tok::Gt) => BinOp::Gt,
                Some(Tok::Le) => BinOp::Le,
                Some(Tok::Ge) => BinOp::Ge,
                Some(Tok::KwIn) => BinOp::In,
                Some(Tok::KwNot) if self.peek_at(1) == Some(&Tok::KwIn) => {
                    self.pos += 2;
                    let r = self.parse_add()?;
                    l = Expr::BinOp(BinOp::NotIn, Box::new(l), Box::new(r));
                    continue;
                }
                _ => break,
            };
            self.pos += 1;
            l = Expr::BinOp(op, Box::new(l), Box::new(self.parse_add()?));
        }
        Ok(l)
    }
    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_mul()?;
        loop {
            let op = match self.peek() { Some(Tok::Plus) => BinOp::Add, Some(Tok::Minus) => BinOp::Sub, _ => break };
            self.pos += 1;
            l = Expr::BinOp(op, Box::new(l), Box::new(self.parse_mul()?));
        }
        Ok(l)
    }
    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => BinOp::Mul, Some(Tok::Slash) => BinOp::Div,
                Some(Tok::SlashSlash) => BinOp::FloorDiv, Some(Tok::Percent) => BinOp::Mod,
                _ => break,
            };
            self.pos += 1;
            l = Expr::BinOp(op, Box::new(l), Box::new(self.parse_unary()?));
        }
        Ok(l)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Minus) => { self.pos += 1; Ok(Expr::UnOp(UnOp::Neg, Box::new(self.parse_unary()?))) }
            Some(Tok::Plus) => { self.pos += 1; Ok(Expr::UnOp(UnOp::Pos, Box::new(self.parse_unary()?))) }
            _ => self.parse_pow(),
        }
    }
    fn parse_pow(&mut self) -> Result<Expr, String> {
        let base = self.parse_postfix()?;
        if matches!(self.peek(), Some(Tok::StarStar)) {
            self.pos += 1;
            return Ok(Expr::BinOp(BinOp::Pow, Box::new(base), Box::new(self.parse_unary()?)));
        }
        Ok(base)
    }
    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Tok::Dot) => {
                    self.pos += 1;
                    let name = self.expect_ident()?;
                    e = Expr::Attr(Box::new(e), name);
                }
                Some(Tok::LParen) => {
                    self.pos += 1;
                    let args = self.parse_call_args()?;
                    self.expect(Tok::RParen)?;
                    e = Expr::Call(Box::new(e), args);
                }
                Some(Tok::LBracket) => {
                    self.pos += 1;
                    e = self.parse_index_or_slice(e)?;
                }
                _ => break,
            }
        }
        Ok(e)
    }
    fn parse_call_args(&mut self) -> Result<Vec<Expr>, String> {
        let mut args = Vec::new();
        if matches!(self.peek(), Some(Tok::RParen)) { return Ok(args); }
        args.push(self.parse_expr()?);
        while matches!(self.peek(), Some(Tok::Comma)) {
            self.pos += 1;
            if matches!(self.peek(), Some(Tok::RParen)) { break; }
            args.push(self.parse_expr()?);
        }
        Ok(args)
    }
    fn parse_index_or_slice(&mut self, target: Expr) -> Result<Expr, String> {
        if matches!(self.peek(), Some(Tok::Colon)) {
            self.pos += 1;
            let end = if matches!(self.peek(), Some(Tok::RBracket)|Some(Tok::Colon)) { None } else { Some(Box::new(self.parse_expr()?)) };
            let step = if matches!(self.peek(), Some(Tok::Colon)) {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RBracket)) { None } else { Some(Box::new(self.parse_expr()?)) }
            } else { None };
            self.expect(Tok::RBracket)?;
            return Ok(Expr::Slice(Box::new(target), None, end, step));
        }
        let idx = self.parse_expr()?;
        if matches!(self.peek(), Some(Tok::Colon)) {
            self.pos += 1;
            let end = if matches!(self.peek(), Some(Tok::RBracket)|Some(Tok::Colon)) { None } else { Some(Box::new(self.parse_expr()?)) };
            let step = if matches!(self.peek(), Some(Tok::Colon)) {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RBracket)) { None } else { Some(Box::new(self.parse_expr()?)) }
            } else { None };
            self.expect(Tok::RBracket)?;
            return Ok(Expr::Slice(Box::new(target), Some(Box::new(idx)), end, step));
        }
        self.expect(Tok::RBracket)?;
        Ok(Expr::Index(Box::new(target), Box::new(idx)))
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek().cloned() {
            Some(Tok::Int(n)) => { self.pos += 1; Ok(Expr::Int(n)) }
            Some(Tok::Float(f)) => { self.pos += 1; Ok(Expr::Float(f)) }
            Some(Tok::Str(s)) => { self.pos += 1; Ok(Expr::Str(s)) }
            Some(Tok::KwTrue) => { self.pos += 1; Ok(Expr::Bool(true)) }
            Some(Tok::KwFalse) => { self.pos += 1; Ok(Expr::Bool(false)) }
            Some(Tok::KwNull) => { self.pos += 1; Ok(Expr::Null) }
            Some(Tok::KwLam) => self.parse_lambda(),
            Some(Tok::Ident(n)) => { self.pos += 1; Ok(Expr::Var(n)) }
            Some(Tok::LParen) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RParen)) { self.pos += 1; return Ok(Expr::Tuple(vec![])); }
                let first = self.parse_expr()?;
                if matches!(self.peek(), Some(Tok::Comma)) {
                    let mut items = vec![first];
                    while matches!(self.peek(), Some(Tok::Comma)) {
                        self.pos += 1;
                        if matches!(self.peek(), Some(Tok::RParen)) { break; }
                        items.push(self.parse_expr()?);
                    }
                    self.expect(Tok::RParen)?;
                    return Ok(Expr::Tuple(items));
                }
                self.expect(Tok::RParen)?;
                Ok(first)
            }
            Some(Tok::LBracket) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RBracket)) { self.pos += 1; return Ok(Expr::List(vec![])); }
                self.parse_list_or_comp()
            }
            Some(Tok::LBrace) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RBrace)) { self.pos += 1; return Ok(Expr::Dict(vec![])); }
                self.parse_dict_set_comp()
            }
            t => Err(format!("unexpected in expr: {:?}", t)),
        }
    }
    fn parse_lambda(&mut self) -> Result<Expr, String> {
        self.pos += 1;
        let mut params = vec![];
        if !matches!(self.peek(), Some(Tok::Colon)) {
            params.push(self.expect_ident()?);
            while matches!(self.peek(), Some(Tok::Comma)) {
                self.pos += 1; params.push(self.expect_ident()?);
            }
        }
        self.expect(Tok::Colon)?;
        Ok(Expr::Lambda(params, Box::new(self.parse_expr()?)))
    }
    fn parse_list_or_comp(&mut self) -> Result<Expr, String> {
        let first = self.parse_expr()?;
        if matches!(self.peek(), Some(Tok::KwFor)) {
            let clauses = self.parse_comp_clauses()?;
            self.expect(Tok::RBracket)?;
            return Ok(Expr::Comp(Box::new(first), clauses, false));
        }
        let mut items = vec![first];
        while matches!(self.peek(), Some(Tok::Comma)) {
            self.pos += 1;
            if matches!(self.peek(), Some(Tok::RBracket)) { break; }
            items.push(self.parse_expr()?);
        }
        self.expect(Tok::RBracket)?;
        Ok(Expr::List(items))
    }
    fn parse_dict_set_comp(&mut self) -> Result<Expr, String> {
        let first = self.parse_expr()?;
        if matches!(self.peek(), Some(Tok::Colon)) {
            self.pos += 1;
            let val = self.parse_expr()?;
            if matches!(self.peek(), Some(Tok::KwFor)) {
                let clauses = self.parse_comp_clauses()?;
                self.expect(Tok::RBrace)?;
                return Ok(Expr::Comp(Box::new(Expr::Tuple(vec![first, val])), clauses, true));
            }
            let mut items = vec![(first, val)];
            while matches!(self.peek(), Some(Tok::Comma)) {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RBrace)) { break; }
                let k = self.parse_expr()?;
                self.expect(Tok::Colon)?;
                items.push((k, self.parse_expr()?));
            }
            self.expect(Tok::RBrace)?;
            Ok(Expr::Dict(items))
        } else {
            if matches!(self.peek(), Some(Tok::KwFor)) {
                let clauses = self.parse_comp_clauses()?;
                self.expect(Tok::RBrace)?;
                return Ok(Expr::Comp(Box::new(first), clauses, false));
            }
            let mut items = vec![first];
            while matches!(self.peek(), Some(Tok::Comma)) {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::RBrace)) { break; }
                items.push(self.parse_expr()?);
            }
            self.expect(Tok::RBrace)?;
            Ok(Expr::Set(items))
        }
    }
    fn parse_comp_clauses(&mut self) -> Result<Vec<CompClause>, String> {
        let mut clauses = Vec::new();
        while matches!(self.peek(), Some(Tok::KwFor)) {
            self.pos += 1;
            let var = self.expect_ident()?;
            self.expect(Tok::KwIn)?;
            let iter = self.parse_or()?;
            let mut cond: Option<Expr> = None;
            while matches!(self.peek(), Some(Tok::KwIf)) {
                self.pos += 1;
                let nc = self.parse_or()?;
                cond = Some(match cond {
                    Some(c) => Expr::BinOp(BinOp::And, Box::new(c), Box::new(nc)),
                    None => nc,
                });
            }
            clauses.push(CompClause { var, iter, cond });
        }
        Ok(clauses)
    }
}
'''

SHIELD_RS = r'''#[derive(Debug, Clone)]
pub enum Val { Int(i64), Float(f64), Str(String), Bool(bool) }
pub fn safe_arith_impl(expr: &str) -> Result<Val, String> {
    let toks = tokenize(expr)?;
    if toks.is_empty() { return Err("empty".into()); }
    let mut p = Parser { toks, pos: 0 };
    let v = p.parse_add()?;
    if p.pos < p.toks.len() { return Err(format!("trailing: {:?}", p.toks[p.pos])); }
    Ok(v)
}
#[derive(Debug, Clone)]
enum T { Int(i64), Float(f64), Str(String), Bool(bool), Plus, Minus, Star, Slash, SlashSlash, Percent, StarStar, LParen, RParen }
fn tokenize(s: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        match c {
            ' '|'\t'|'\n'|'\r' => { i += 1; }
            '+' => { out.push(T::Plus); i += 1; }
            '-' => { out.push(T::Minus); i += 1; }
            '*' => { if i+1 < cs.len() && cs[i+1] == '*' { out.push(T::StarStar); i += 2; } else { out.push(T::Star); i += 1; } }
            '/' => { if i+1 < cs.len() && cs[i+1] == '/' { out.push(T::SlashSlash); i += 2; } else { out.push(T::Slash); i += 1; } }
            '%' => { out.push(T::Percent); i += 1; }
            '(' => { out.push(T::LParen); i += 1; }
            ')' => { out.push(T::RParen); i += 1; }
            '"'|'\'' => {
                let q = c; i += 1;
                let mut buf = String::new();
                let mut closed = false;
                while i < cs.len() {
                    let cc = cs[i];
                    if cc == '\\' && i+1 < cs.len() {
                        let n = cs[i+1];
                        buf.push(match n { 'n'=>'\n', 't'=>'\t', 'r'=>'\r', '\\'=>'\\', '"'=>'"', '\''=>'\'', _=>n });
                        i += 2; continue;
                    }
                    if cc == q { i += 1; closed = true; break; }
                    buf.push(cc); i += 1;
                }
                if !closed { return Err("unterminated string".into()); }
                out.push(T::Str(buf));
            }
            '0'..='9' => {
                let start = i;
                if c == '0' && i+1 < cs.len() {
                    match cs[i+1] {
                        'x'|'X' => {
                            i += 2; let ns = i;
                            while i < cs.len() && cs[i].is_ascii_hexdigit() { i += 1; }
                            let hs: String = cs[ns..i].iter().collect();
                            out.push(T::Int(i64::from_str_radix(&hs, 16).map_err(|e| format!("{}", e))?));
                            continue;
                        }
                        'b'|'B' => {
                            i += 2; let ns = i;
                            while i < cs.len() && matches!(cs[i], '0'|'1') { i += 1; }
                            let bs: String = cs[ns..i].iter().collect();
                            out.push(T::Int(i64::from_str_radix(&bs, 2).map_err(|e| format!("{}", e))?));
                            continue;
                        }
                        _ => {}
                    }
                }
                while i < cs.len() && cs[i].is_ascii_digit() { i += 1; }
                let mut is_f = false;
                if i < cs.len() && cs[i] == '.' && i+1 < cs.len() && cs[i+1].is_ascii_digit() {
                    is_f = true; i += 1;
                    while i < cs.len() && cs[i].is_ascii_digit() { i += 1; }
                }
                let ns: String = cs[start..i].iter().collect();
                if is_f { out.push(T::Float(ns.parse().map_err(|e| format!("{}", e))?)); }
                else { out.push(T::Int(ns.parse().map_err(|e| format!("{}", e))?)); }
            }
            c if c.is_alphabetic() => {
                let start = i;
                while i < cs.len() && cs[i].is_alphabetic() { i += 1; }
                let w: String = cs[start..i].iter().collect();
                match w.to_lowercase().as_str() {
                    "true"|"صح"|"صحيح"|"نعم" => out.push(T::Bool(true)),
                    "false"|"خطأ"|"لا" => out.push(T::Bool(false)),
                    _ => return Err(format!("unknown word: {}", w)),
                }
            }
            _ => return Err(format!("unknown char: {:?}", c)),
        }
    }
    Ok(out)
}
struct Parser { toks: Vec<T>, pos: usize }
impl Parser {
    fn peek(&self) -> Option<&T> { self.toks.get(self.pos) }
    fn parse_add(&mut self) -> Result<Val, String> {
        let mut l = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(T::Plus) => { self.pos += 1; l = add(l, self.parse_mul()?)?; }
                Some(T::Minus) => { self.pos += 1; l = sub(l, self.parse_mul()?)?; }
                _ => break,
            }
        }
        Ok(l)
    }
    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut l = self.parse_pow()?;
        loop {
            match self.peek() {
                Some(T::Star) => { self.pos += 1; l = mul(l, self.parse_pow()?)?; }
                Some(T::Slash) => { self.pos += 1; l = div(l, self.parse_pow()?)?; }
                Some(T::SlashSlash) => { self.pos += 1; l = fdiv(l, self.parse_pow()?)?; }
                Some(T::Percent) => { self.pos += 1; l = rem(l, self.parse_pow()?)?; }
                _ => break,
            }
        }
        Ok(l)
    }
    fn parse_pow(&mut self) -> Result<Val, String> {
        let b = self.parse_unary()?;
        if matches!(self.peek(), Some(T::StarStar)) {
            self.pos += 1;
            return pow(b, self.parse_unary()?);
        }
        Ok(b)
    }
    fn parse_unary(&mut self) -> Result<Val, String> {
        match self.peek() {
            Some(T::Minus) => { self.pos += 1; neg(self.parse_unary()?) }
            Some(T::Plus) => { self.pos += 1; self.parse_unary() }
            _ => self.parse_atom(),
        }
    }
    fn parse_atom(&mut self) -> Result<Val, String> {
        match self.peek().cloned() {
            Some(T::Int(n)) => { self.pos += 1; Ok(Val::Int(n)) }
            Some(T::Float(f)) => { self.pos += 1; Ok(Val::Float(f)) }
            Some(T::Str(s)) => { self.pos += 1; Ok(Val::Str(s)) }
            Some(T::Bool(b)) => { self.pos += 1; Ok(Val::Bool(b)) }
            Some(T::LParen) => {
                self.pos += 1;
                let v = self.parse_add()?;
                match self.peek() { Some(T::RParen) => { self.pos += 1; Ok(v) } _ => Err("expected )".into()) }
            }
            t => Err(format!("unexpected: {:?}", t)),
        }
    }
}
fn num(v: &Val) -> Result<f64, String> {
    match v { Val::Int(n) => Ok(*n as f64), Val::Float(f) => Ok(*f), Val::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }), _ => Err("not num".into()) }
}
fn is_f(a: &Val, b: &Val) -> bool { matches!(a, Val::Float(_)) || matches!(b, Val::Float(_)) }
fn add(a: Val, b: Val) -> Result<Val, String> {
    match (&a, &b) {
        (Val::Str(x), Val::Str(y)) => Ok(Val::Str(format!("{}{}", x, y))),
        (Val::Str(x), _) => Ok(Val::Str(format!("{}{}", x, show(&b)))),
        _ if is_f(&a, &b) => Ok(Val::Float(num(&a)? + num(&b)?)),
        _ => match (a, b) { (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x + y)), _ => Err("add".into()) },
    }
}
fn sub(a: Val, b: Val) -> Result<Val, String> {
    if is_f(&a, &b) { Ok(Val::Float(num(&a)? - num(&b)?)) }
    else { match (a, b) { (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x - y)), _ => Err("sub".into()) } }
}
fn mul(a: Val, b: Val) -> Result<Val, String> {
    if is_f(&a, &b) { Ok(Val::Float(num(&a)? * num(&b)?)) }
    else { match (a, b) { (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x * y)), _ => Err("mul".into()) } }
}
fn div(a: Val, b: Val) -> Result<Val, String> {
    let bn = num(&b)?;
    if bn == 0.0 { return Err("div by 0".into()); }
    Ok(Val::Float(num(&a)? / bn))
}
fn fdiv(a: Val, b: Val) -> Result<Val, String> {
    let bn = num(&b)?;
    if bn == 0.0 { return Err("div by 0".into()); }
    if is_f(&a, &b) { Ok(Val::Float((num(&a)? / bn).floor())) }
    else { match (a, b) { (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x / y)), _ => Err("fdiv".into()) } }
}
fn rem(a: Val, b: Val) -> Result<Val, String> {
    let bn = num(&b)?;
    if bn == 0.0 { return Err("mod 0".into()); }
    if is_f(&a, &b) { Ok(Val::Float(num(&a)? % bn)) }
    else { match (a, b) { (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x % y)), _ => Err("rem".into()) } }
}
fn pow(a: Val, b: Val) -> Result<Val, String> {
    if is_f(&a, &b) { Ok(Val::Float(num(&a)?.powf(num(&b)?))) }
    else { match (a, b) {
        (Val::Int(x), Val::Int(y)) if y >= 0 => Ok(Val::Int(x.pow(y as u32))),
        (Val::Int(x), Val::Int(y)) => Ok(Val::Float((x as f64).powf(y as f64))),
        _ => Err("pow".into()),
    }}
}
fn neg(a: Val) -> Result<Val, String> {
    match a { Val::Int(n) => Ok(Val::Int(-n)), Val::Float(f) => Ok(Val::Float(-f)), _ => Err("neg".into()) }
}
fn show(v: &Val) -> String {
    match v {
        Val::Int(n) => n.to_string(), Val::Float(f) => format!("{}", f),
        Val::Str(s) => s.clone(), Val::Bool(b) => if *b { "true".into() } else { "false".into() },
    }
}
'''

# ═══════════════════════════════════════════════════════════════════
#              EVAL.RS + LIB.RS (compressed to save space)
# ═══════════════════════════════════════════════════════════════════

EVAL_RS = r'''use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::cell::RefCell;
use crate::ast::*;
use crate::env::Env;
use crate::value::*;

extern "C" {
    fn sum_squares_f64(d: *const f64, n: usize) -> f64;
    fn dot_product_f64(a: *const f64, b: *const f64, n: usize) -> f64;
    fn add_vec_f64(a: *const f64, b: *const f64, o: *mut f64, n: usize);
    fn mul_vec_f64(a: *const f64, b: *const f64, o: *mut f64, n: usize);
    fn sum_f64(d: *const f64, n: usize) -> f64;
    fn max_f64(d: *const f64, n: usize) -> f64;
    fn min_f64(d: *const f64, n: usize) -> f64;
}
enum Ctl { Normal, Break, Continue, Return(Value) }
pub struct Ctx { pub out: String, pub depth: usize }
impl Ctx { pub fn new() -> Self { Self { out: String::new(), depth: 0 } } }

pub fn execute(stmts: &[Stmt], env: &Rc<RefCell<Env>>) -> Result<(Value, String), String> {
    let mut ctx = Ctx::new();
    match exec_block(stmts, env, &mut ctx)? {
        Ctl::Return(v) => Ok((v, ctx.out)),
        _ => Ok((Value::Null, ctx.out)),
    }
}
fn exec_block(stmts: &[Stmt], env: &Rc<RefCell<Env>>, ctx: &mut Ctx) -> Result<Ctl, String> {
    for s in stmts {
        match exec_stmt(s, env, ctx)? { Ctl::Normal => {} other => return Ok(other) }
    }
    Ok(Ctl::Normal)
}
fn exec_stmt(stmt: &Stmt, env: &Rc<RefCell<Env>>, ctx: &mut Ctx) -> Result<Ctl, String> {
    match stmt {
        Stmt::Expr(e) => { eval_expr(e, env, ctx)?; Ok(Ctl::Normal) }
        Stmt::Assign(n, e) => { let v = eval_expr(e, env, ctx)?; env.borrow_mut().assign(n.clone(), v); Ok(Ctl::Normal) }
        Stmt::AugAssign(n, op, e) => {
            let c = env.borrow().lookup(n).ok_or(format!("undefined: {}", n))?;
            let r = eval_expr(e, env, ctx)?;
            let v = apply_binop(*op, c, r)?;
            env.borrow_mut().assign(n.clone(), v); Ok(Ctl::Normal)
        }
        Stmt::MultiAssign(ns, es) => {
            let mut vs = Vec::new();
            for e in es { vs.push(eval_expr(e, env, ctx)?); }
            if vs.len() != ns.len() { return Err("multi mismatch".into()); }
            for (n, v) in ns.iter().zip(vs) { env.borrow_mut().assign(n.clone(), v); }
            Ok(Ctl::Normal)
        }
        Stmt::NullCoalesceAssign(n, e) => {
            let cur = env.borrow().lookup(n);
            let empty = cur.as_ref().map(|v| is_empty(v)).unwrap_or(true);
            if empty { let v = eval_expr(e, env, ctx)?; env.borrow_mut().assign(n.clone(), v); }
            Ok(Ctl::Normal)
        }
        Stmt::AttrAssign(t, n, e) => {
            let tgt = eval_expr(t, env, ctx)?;
            let val = eval_expr(e, env, ctx)?;
            match tgt {
                Value::Instance(i) => { i.borrow_mut().attrs.insert(n.clone(), val); Ok(Ctl::Normal) }
                _ => Err("cannot assign attr".into()),
            }
        }
        Stmt::If(c, t, elifs, eb) => {
            if eval_expr(c, env, ctx)?.truthy() { exec_block(t, env, ctx) }
            else {
                for (cc, bb) in elifs {
                    if eval_expr(cc, env, ctx)?.truthy() { return exec_block(bb, env, ctx); }
                }
                if let Some(e) = eb { exec_block(e, env, ctx) } else { Ok(Ctl::Normal) }
            }
        }
        Stmt::While(c, b) => {
            let mut it = 0;
            while eval_expr(c, env, ctx)?.truthy() {
                it += 1; if it > 10000 { return Err("loop limit".into()); }
                match exec_block(b, env, ctx)? {
                    Ctl::Break => break, Ctl::Continue => continue,
                    Ctl::Return(v) => return Ok(Ctl::Return(v)), _ => {}
                }
            }
            Ok(Ctl::Normal)
        }
        Stmt::For(v, it, b) => {
            let itv = eval_expr(it, env, ctx)?;
            let items = iter_to_vec(&itv)?;
            let mut n = 0;
            for x in items {
                n += 1; if n > 10000 { return Err("for limit".into()); }
                env.borrow_mut().assign(v.clone(), x);
                match exec_block(b, env, ctx)? {
                    Ctl::Break => break, Ctl::Continue => continue,
                    Ctl::Return(x) => return Ok(Ctl::Return(x)), _ => {}
                }
            }
            Ok(Ctl::Normal)
        }
        Stmt::FuncDef(n, ps, b) => {
            let f = FuncDef { params: ps.clone(), body: b.clone(), closure: env.clone() };
            env.borrow_mut().assign(n.clone(), Value::Func(Rc::new(f))); Ok(Ctl::Normal)
        }
        Stmt::ClassDef(n, ps, ms) => {
            let mut parent_classes = Vec::new();
            for pn in ps {
                if let Some(v) = env.borrow().lookup(pn) {
                    if let Value::Class(c) = v { parent_classes.push(c); }
                }
            }
            let mut methods = HashMap::new();
            let mut attrs = HashMap::new();
            for m in ms {
                match m {
                    ClassMember::Method(mn, p, b) => {
                        let f = FuncDef { params: p.clone(), body: b.clone(), closure: env.clone() };
                        methods.insert(mn.clone(), Rc::new(f));
                    }
                    ClassMember::Attr(an, e) => { attrs.insert(an.clone(), eval_expr(e, env, ctx)?); }
                }
            }
            let cd = Rc::new(ClassDef { name: n.clone(), parents: parent_classes, methods, attrs });
            env.borrow_mut().assign(n.clone(), Value::Class(cd)); Ok(Ctl::Normal)
        }
        Stmt::Return(e) => {
            let v = match e { Some(x) => eval_expr(x, env, ctx)?, None => Value::Null };
            Ok(Ctl::Return(v))
        }
        Stmt::Break => Ok(Ctl::Break),
        Stmt::Continue => Ok(Ctl::Continue),
        Stmt::Try(b, hs, fin) => {
            let res = exec_block(b, env, ctx);
            let fr = match res {
                Ok(c) => Ok(c),
                Err(e) => {
                    let mut handled = false;
                    let mut hres = Ok(Ctl::Normal);
                    for (var, hb) in hs {
                        if let Some(v) = var { env.borrow_mut().assign(v.clone(), Value::Str(e.clone())); }
                        hres = exec_block(hb, env, ctx);
                        handled = true; break;
                    }
                    if handled { hres } else { Err(e) }
                }
            };
            if let Some(f) = fin { exec_block(f, env, ctx)?; }
            fr
        }
        Stmt::With(e, v, b) => {
            let cm = eval_expr(e, env, ctx)?;
            if let Some(name) = v { env.borrow_mut().assign(name.clone(), cm); }
            exec_block(b, env, ctx)
        }
        Stmt::Match(e, cases) => {
            let val = eval_expr(e, env, ctx)?;
            for c in cases {
                let mut matched = false;
                let mut bs = Vec::new();
                for p in &c.patterns {
                    if match_pattern(p, &val, &mut bs) { matched = true; break; }
                }
                if !matched { continue; }
                let ce = Rc::new(RefCell::new(Env::with_parent(env.clone())));
                for (k, v) in bs { ce.borrow_mut().assign(k, v); }
                if let Some(g) = &c.guard {
                    if !eval_expr(g, &ce, ctx)?.truthy() { continue; }
                }
                return exec_block(&c.body, &ce, ctx);
            }
            Ok(Ctl::Normal)
        }
        Stmt::Import(_) => Ok(Ctl::Normal),
    }
}
fn eval_expr(expr: &Expr, env: &Rc<RefCell<Env>>, ctx: &mut Ctx) -> Result<Value, String> {
    match expr {
        Expr::Int(n) => Ok(Value::Int(*n)),
        Expr::Float(f) => Ok(Value::Float(*f)),
        Expr::Str(s) => Ok(Value::Str(s.clone())),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Null => Ok(Value::Null),
        Expr::Var(n) => env.borrow().lookup(n).ok_or(format!("undefined: {}", n)),
        Expr::BinOp(op, l, r) => {
            if matches!(op, BinOp::And) {
                let lv = eval_expr(l, env, ctx)?;
                if !lv.truthy() { return Ok(Value::Bool(false)); }
                return Ok(Value::Bool(eval_expr(r, env, ctx)?.truthy()));
            }
            if matches!(op, BinOp::Or) {
                let lv = eval_expr(l, env, ctx)?;
                if lv.truthy() { return Ok(Value::Bool(true)); }
                return Ok(Value::Bool(eval_expr(r, env, ctx)?.truthy()));
            }
            let lv = eval_expr(l, env, ctx)?;
            let rv = eval_expr(r, env, ctx)?;
            apply_binop(*op, lv, rv)
        }
        Expr::UnOp(op, e) => {
            let v = eval_expr(e, env, ctx)?;
            match op {
                UnOp::Neg => match v { Value::Int(n) => Ok(Value::Int(-n)), Value::Float(f) => Ok(Value::Float(-f)), _ => Err("neg".into()) },
                UnOp::Pos => Ok(v),
                UnOp::Not => Ok(Value::Bool(!v.truthy())),
            }
        }
        Expr::Call(c, args) => eval_call(c, args, env, ctx),
        Expr::Attr(t, n) => { let tv = eval_expr(t, env, ctx)?; lookup_attr(&tv, n) }
        Expr::Index(t, i) => { let tv = eval_expr(t, env, ctx)?; let iv = eval_expr(i, env, ctx)?; index_value(tv, iv) }
        Expr::Slice(t, s, e, st) => {
            let tv = eval_expr(t, env, ctx)?;
            let sv = match s { Some(x) => Some(eval_expr(x, env, ctx)?.as_i64()?), None => None };
            let ev = match e { Some(x) => Some(eval_expr(x, env, ctx)?.as_i64()?), None => None };
            let stv = match st { Some(x) => Some(eval_expr(x, env, ctx)?.as_i64()?), None => None };
            slice_value(tv, sv, ev, stv)
        }
        Expr::List(items) => {
            let mut o = Vec::new();
            for i in items { o.push(eval_expr(i, env, ctx)?); }
            Ok(Value::List(o))
        }
        Expr::Dict(items) => {
            let mut d = HashMap::new();
            for (k, v) in items { d.insert(eval_expr(k, env, ctx)?.to_string(), eval_expr(v, env, ctx)?); }
            Ok(Value::Dict(d))
        }
        Expr::Set(items) => {
            let mut s = HashSet::new();
            for i in items { s.insert(eval_expr(i, env, ctx)?.to_string()); }
            Ok(Value::Set(s))
        }
        Expr::Tuple(items) => {
            let mut o = Vec::new();
            for i in items { o.push(eval_expr(i, env, ctx)?); }
            Ok(Value::Tuple(o))
        }
        Expr::Ternary(c, t, e) => {
            if eval_expr(c, env, ctx)?.truthy() { eval_expr(t, env, ctx) } else { eval_expr(e, env, ctx) }
        }
        Expr::NullCoalesce(l, r) => {
            match eval_expr(l, env, ctx) {
                Ok(lv) if !is_empty(&lv) => Ok(lv),
                _ => eval_expr(r, env, ctx),
            }
        }
        Expr::Comp(b, cs, isd) => eval_comp(b, cs, *isd, env, ctx),
        Expr::Lambda(ps, b) => {
            let f = FuncDef { params: ps.clone(), body: vec![Stmt::Return(Some((**b).clone()))], closure: env.clone() };
            Ok(Value::Func(Rc::new(f)))
        }
    }
}
fn eval_call(callee: &Expr, args: &[Expr], env: &Rc<RefCell<Env>>, ctx: &mut Ctx) -> Result<Value, String> {
    if let Expr::Var(name) = callee {
        if name == "__print__" {
            let mut parts = Vec::new();
            for a in args { parts.push(eval_expr(a, env, ctx)?.to_string()); }
            let line = interpolate(&parts.join(" "), env);
            ctx.out.push_str(&line); ctx.out.push('\n');
            return Ok(Value::Null);
        }
        if let Some(b) = call_builtin(name, args, env, ctx)? { return Ok(b); }
    }
    if let Expr::Attr(target, mn) = callee {
        let tgt = eval_expr(target, env, ctx)?;
        let mut av = Vec::new();
        for a in args { av.push(eval_expr(a, env, ctx)?); }
        return call_method(&tgt, mn, av, ctx);
    }
    let f = eval_expr(callee, env, ctx)?;
    let mut av = Vec::new();
    for a in args { av.push(eval_expr(a, env, ctx)?); }
    call_value(f, av, ctx)
}
fn call_value(f: Value, args: Vec<Value>, ctx: &mut Ctx) -> Result<Value, String> {
    match f {
        Value::Func(fd) => {
            ctx.depth += 1;
            if ctx.depth > 200 { ctx.depth -= 1; return Err("rec limit".into()); }
            let local = Rc::new(RefCell::new(Env::with_parent(fd.closure.clone())));
            for (p, a) in fd.params.iter().zip(args) { local.borrow_mut().assign(p.clone(), a); }
            let res = exec_block(&fd.body, &local, ctx);
            ctx.depth -= 1;
            match res? { Ctl::Return(v) => Ok(v), _ => Ok(Value::Null) }
        }
        Value::Class(cd) => instantiate(cd, args, ctx),
        _ => Err("not callable".into()),
    }
}
fn instantiate(cd: Rc<ClassDef>, args: Vec<Value>, ctx: &mut Ctx) -> Result<Value, String> {
    let inst = Rc::new(RefCell::new(Instance { class: cd.clone(), attrs: HashMap::new() }));
    let init = cd.methods.get("__init__").or_else(|| cd.methods.get("بناء")).cloned();
    if let Some(m) = init {
        let local = Rc::new(RefCell::new(Env::with_parent(m.closure.clone())));
        local.borrow_mut().assign("self".to_string(), Value::Instance(inst.clone()));
        for (p, a) in m.params.iter().skip(1).zip(args) { local.borrow_mut().assign(p.clone(), a); }
        ctx.depth += 1;
        if ctx.depth > 200 { ctx.depth -= 1; return Err("rec in init".into()); }
        let _ = exec_block(&m.body, &local, ctx);
        ctx.depth -= 1;
    }
    Ok(Value::Instance(inst))
}
fn lookup_attr(v: &Value, name: &str) -> Result<Value, String> {
    match v {
        Value::Instance(inst) => {
            let b = inst.borrow();
            if let Some(a) = b.attrs.get(name) { return Ok(a.clone()); }
            if let Some(m) = find_method(&b.class, name) { return Ok(bind_method(m, inst.clone())); }
            if let Some(a) = find_class_attr(&b.class, name) { return Ok(a.clone()); }
            Err(format!("no attr '{}'", name))
        }
        Value::Class(cd) => {
            if let Some(m) = cd.methods.get(name) { return Ok(Value::Func(m.clone())); }
            if let Some(a) = cd.attrs.get(name) { return Ok(a.clone()); }
            for p in &cd.parents {
                if let Some(m) = find_method(p, name) { return Ok(Value::Func(m)); }
                if let Some(a) = find_class_attr(p, name) { return Ok(a.clone()); }
            }
            Err(format!("no attr '{}'", name))
        }
        _ => Err(format!("no attr '{}'", name)),
    }
}
fn find_method(cd: &Rc<ClassDef>, name: &str) -> Option<Rc<FuncDef>> {
    if let Some(m) = cd.methods.get(name) { return Some(m.clone()); }
    for p in &cd.parents { if let Some(m) = find_method(p, name) { return Some(m); } }
    None
}
fn find_class_attr(cd: &Rc<ClassDef>, name: &str) -> Option<Value> {
    if let Some(a) = cd.attrs.get(name) { return Some(a.clone()); }
    for p in &cd.parents { if let Some(a) = find_class_attr(p, name) { return Some(a); } }
    None
}
fn bind_method(m: Rc<FuncDef>, inst: Rc<RefCell<Instance>>) -> Value {
    let ne = Rc::new(RefCell::new(Env::with_parent(m.closure.clone())));
    ne.borrow_mut().assign("self".to_string(), Value::Instance(inst));
    let params: Vec<String> = m.params.iter().filter(|p| p.as_str() != "self").cloned().collect();
    Value::Func(Rc::new(FuncDef { params, body: m.body.clone(), closure: ne }))
}
fn call_method(obj: &Value, name: &str, args: Vec<Value>, ctx: &mut Ctx) -> Result<Value, String> {
    if let Value::Instance(inst) = obj {
        let b = inst.borrow();
        if let Some(m) = find_method(&b.class, name) {
            drop(b);
            let local = Rc::new(RefCell::new(Env::with_parent(m.closure.clone())));
            local.borrow_mut().assign("self".to_string(), obj.clone());
            for (p, a) in m.params.iter().skip(1).zip(args) { local.borrow_mut().assign(p.clone(), a); }
            ctx.depth += 1;
            if ctx.depth > 200 { ctx.depth -= 1; return Err("rec limit".into()); }
            let res = exec_block(&m.body, &local, ctx);
            ctx.depth -= 1;
            return match res? { Ctl::Return(v) => Ok(v), _ => Ok(Value::Null) };
        }
        return Err(format!("no method '{}'", name));
    }
    if let Value::Str(s) = obj { return string_method(s, name, args); }
    if let Value::List(l) = obj { return list_method(l, name, args); }
    if let Value::Dict(d) = obj { return dict_method(d, name, args); }
    Err(format!("no method '{}'", name))
}
fn string_method(s: &str, name: &str, args: Vec<Value>) -> Result<Value, String> {
    match name {
        "upper" => Ok(Value::Str(s.to_uppercase())),
        "lower" => Ok(Value::Str(s.to_lowercase())),
        "strip" => Ok(Value::Str(s.trim().to_string())),
        "split" => match args.get(0).map(|v| v.to_string()) {
            Some(sep) => Ok(Value::List(s.split(&sep).map(|x| Value::Str(x.to_string())).collect())),
            None => Ok(Value::List(s.split_whitespace().map(|x| Value::Str(x.to_string())).collect())),
        },
        "replace" if args.len() >= 2 => Ok(Value::Str(s.replace(&args[0].to_string(), &args[1].to_string()))),
        "startswith" if !args.is_empty() => Ok(Value::Bool(s.starts_with(&args[0].to_string()))),
        "endswith" if !args.is_empty() => Ok(Value::Bool(s.ends_with(&args[0].to_string()))),
        "find" if !args.is_empty() => Ok(Value::Int(s.find(&args[0].to_string()).map(|i| i as i64).unwrap_or(-1))),
        "count" if !args.is_empty() => Ok(Value::Int(s.matches(&args[0].to_string()).count() as i64)),
        "join" if !args.is_empty() => {
            if let Value::List(l) = &args[0] {
                Ok(Value::Str(l.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(s)))
            } else { Err("join needs list".into()) }
        }
        "title" => Ok(Value::Str(s.split_whitespace().map(|w| {
            let mut c = w.chars();
            match c.next() { Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(), None => String::new() }
        }).collect::<Vec<_>>().join(" "))),
        _ => Err(format!("no string method '{}'", name)),
    }
}
fn list_method(l: &[Value], name: &str, args: Vec<Value>) -> Result<Value, String> {
    match name {
        "pop" => if l.is_empty() { Err("pop empty".into()) } else {
            if let Some(Value::Int(i)) = args.get(0) {
                let idx = *i as usize;
                if idx < l.len() { Ok(l[idx].clone()) } else { Err("out of range".into()) }
            } else { Ok(l.last().unwrap().clone()) }
        }
        "index" if !args.is_empty() => {
            for (i, v) in l.iter().enumerate() { if values_equal(v, &args[0]) { return Ok(Value::Int(i as i64)); } }
            Ok(Value::Int(-1))
        }
        "count" if !args.is_empty() => Ok(Value::Int(l.iter().filter(|v| values_equal(v, &args[0])).count() as i64)),
        "copy" => Ok(Value::List(l.to_vec())),
        "reverse" => { let mut r = l.to_vec(); r.reverse(); Ok(Value::List(r)) }
        _ => Err(format!("no list method '{}'", name)),
    }
}
fn dict_method(d: &HashMap<String, Value>, name: &str, args: Vec<Value>) -> Result<Value, String> {
    match name {
        "keys" => Ok(Value::List(d.keys().map(|k| Value::Str(k.clone())).collect())),
        "values" => Ok(Value::List(d.values().cloned().collect())),
        "items" => Ok(Value::List(d.iter().map(|(k, v)| Value::Tuple(vec![Value::Str(k.clone()), v.clone()])).collect())),
        "get" if !args.is_empty() => {
            let k = args[0].to_string();
            Ok(d.get(&k).cloned().unwrap_or_else(|| args.get(1).cloned().unwrap_or(Value::Null)))
        }
        "copy" => Ok(Value::Dict(d.clone())),
        _ => Err(format!("no dict method '{}'", name)),
    }
}
fn call_builtin(name: &str, args: &[Expr], env: &Rc<RefCell<Env>>, ctx: &mut Ctx) -> Result<Option<Value>, String> {
    let mut argv = Vec::new();
    for a in args { argv.push(eval_expr(a, env, ctx)?); }
    match name {
        "len"|"طول" => Ok(Some(Value::Int(match argv.get(0) {
            Some(Value::Str(s)) => s.chars().count() as i64,
            Some(Value::List(l)) => l.len() as i64,
            Some(Value::Dict(d)) => d.len() as i64,
            Some(Value::Set(s)) => s.len() as i64,
            Some(Value::Tuple(t)) => t.len() as i64,
            _ => 0,
        }))),
        "range"|"نطاق" => {
            let ns: Vec<i64> = argv.iter().map(|v| v.as_i64().unwrap_or(0)).collect();
            let (s, e, st) = match ns.len() { 1 => (0, ns[0], 1), 2 => (ns[0], ns[1], 1), 3 => (ns[0], ns[1], ns[2]), _ => (0, 0, 1) };
            if st == 0 { return Ok(Some(Value::List(vec![]))); }
            let mut o = Vec::new(); let mut c = s; let mut n = 0;
            while (st > 0 && c < e) || (st < 0 && c > e) {
                o.push(Value::Int(c)); c += st; n += 1;
                if n > 100000 { break; }
            }
            Ok(Some(Value::List(o)))
        }
        "abs"|"مطلق" => Ok(Some(match argv.get(0) {
            Some(Value::Int(n)) => Value::Int(n.abs()),
            Some(Value::Float(f)) => Value::Float(f.abs()),
            _ => Value::Int(0),
        })),
        "sum"|"مجموع" => {
            if let Some(Value::List(l)) = argv.get(0) {
                let nums: Vec<f64> = l.iter().filter_map(|v| v.as_f64()).collect();
                let r = unsafe { sum_f64(nums.as_ptr(), nums.len()) };
                if l.iter().all(|v| matches!(v, Value::Int(_))) { return Ok(Some(Value::Int(r as i64))); }
                return Ok(Some(Value::Float(r)));
            }
            Ok(Some(Value::Int(0)))
        }
        "min" => {
            if let Some(Value::List(l)) = argv.get(0) {
                let nums: Vec<f64> = l.iter().filter_map(|v| v.as_f64()).collect();
                if nums.is_empty() { return Ok(Some(Value::Null)); }
                return Ok(Some(Value::Float(unsafe { min_f64(nums.as_ptr(), nums.len()) })));
            }
            Ok(Some(argv.get(0).cloned().unwrap_or(Value::Null)))
        }
        "max" => {
            if let Some(Value::List(l)) = argv.get(0) {
                let nums: Vec<f64> = l.iter().filter_map(|v| v.as_f64()).collect();
                if nums.is_empty() { return Ok(Some(Value::Null)); }
                return Ok(Some(Value::Float(unsafe { max_f64(nums.as_ptr(), nums.len()) })));
            }
            Ok(Some(argv.get(0).cloned().unwrap_or(Value::Null)))
        }
        "str"|"نص" => Ok(Some(Value::Str(argv.get(0).map(|v| v.to_string()).unwrap_or_default()))),
        "int"|"عدد_صحيح" => Ok(Some(Value::Int(match argv.get(0) {
            Some(Value::Int(n)) => *n, Some(Value::Float(f)) => *f as i64,
            Some(Value::Str(s)) => s.trim().parse().unwrap_or(0), Some(Value::Bool(b)) => if *b { 1 } else { 0 }, _ => 0,
        }))),
        "float"|"عشري" => Ok(Some(Value::Float(match argv.get(0) {
            Some(Value::Int(n)) => *n as f64, Some(Value::Float(f)) => *f,
            Some(Value::Str(s)) => s.trim().parse().unwrap_or(0.0), _ => 0.0,
        }))),
        "bool"|"منطقي" => Ok(Some(Value::Bool(argv.get(0).map(|v| v.truthy()).unwrap_or(false)))),
        "list"|"قائمة" => Ok(Some(Value::List(argv.get(0).map(|v| iter_to_vec(v).unwrap_or_default()).unwrap_or_default()))),
        "sorted"|"مرتب" => {
            let mut v = argv.get(0).map(|x| iter_to_vec(x).unwrap_or_default()).unwrap_or_default();
            v.sort_by(|a, b| a.as_f64().unwrap_or(0.0).partial_cmp(&b.as_f64().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal));
            Ok(Some(Value::List(v)))
        }
        "sum_squares"|"مجموع_مربعات" => {
            if let Some(Value::List(l)) = argv.get(0) {
                let nums: Vec<f64> = l.iter().filter_map(|v| v.as_f64()).collect();
                Ok(Some(Value::Float(unsafe { sum_squares_f64(nums.as_ptr(), nums.len()) })))
            } else { Err("sum_squares: list".into()) }
        }
        "dot" => {
            if let (Some(Value::List(a)), Some(Value::List(b))) = (argv.get(0), argv.get(1)) {
                let na: Vec<f64> = a.iter().filter_map(|v| v.as_f64()).collect();
                let nb: Vec<f64> = b.iter().filter_map(|v| v.as_f64()).collect();
                let n = na.len().min(nb.len());
                Ok(Some(Value::Float(unsafe { dot_product_f64(na.as_ptr(), nb.as_ptr(), n) })))
            } else { Err("dot: lists".into()) }
        }
        "vec_add" => {
            if let (Some(Value::List(a)), Some(Value::List(b))) = (argv.get(0), argv.get(1)) {
                let na: Vec<f64> = a.iter().filter_map(|v| v.as_f64()).collect();
                let nb: Vec<f64> = b.iter().filter_map(|v| v.as_f64()).collect();
                let n = na.len().min(nb.len());
                let mut o = vec![0.0; n];
                unsafe { add_vec_f64(na.as_ptr(), nb.as_ptr(), o.as_mut_ptr(), n); }
                Ok(Some(Value::List(o.into_iter().map(Value::Float).collect())))
            } else { Err("vec_add: lists".into()) }
        }
        "vec_mul" => {
            if let (Some(Value::List(a)), Some(Value::List(b))) = (argv.get(0), argv.get(1)) {
                let na: Vec<f64> = a.iter().filter_map(|v| v.as_f64()).collect();
                let nb: Vec<f64> = b.iter().filter_map(|v| v.as_f64()).collect();
                let n = na.len().min(nb.len());
                let mut o = vec![0.0; n];
                unsafe { mul_vec_f64(na.as_ptr(), nb.as_ptr(), o.as_mut_ptr(), n); }
                Ok(Some(Value::List(o.into_iter().map(Value::Float).collect())))
            } else { Err("vec_mul: lists".into()) }
        }
        _ => Ok(None),
    }
}
fn eval_comp(b: &Expr, cs: &[CompClause], isd: bool, env: &Rc<RefCell<Env>>, ctx: &mut Ctx) -> Result<Value, String> {
    let mut rs: Vec<Value> = Vec::new();
    let mut ds: Vec<(Value, Value)> = Vec::new();
    fn rec(b: &Expr, cs: &[CompClause], ci: usize, env: Rc<RefCell<Env>>, ctx: &mut Ctx, rs: &mut Vec<Value>, ds: &mut Vec<(Value, Value)>, isd: bool) -> Result<(), String> {
        if ci >= cs.len() {
            let v = eval_expr(b, &env, ctx)?;
            if isd {
                if let Value::Tuple(t) = v { if t.len() == 2 { ds.push((t[0].clone(), t[1].clone())); } }
            } else { rs.push(v); }
            return Ok(());
        }
        let cl = &cs[ci];
        let iv = eval_expr(&cl.iter, &env, ctx)?;
        for x in iter_to_vec(&iv)? {
            let ch = Rc::new(RefCell::new(Env::with_parent(env.clone())));
            ch.borrow_mut().assign(cl.var.clone(), x);
            if let Some(c) = &cl.cond { if !eval_expr(c, &ch, ctx)?.truthy() { continue; } }
            rec(b, cs, ci + 1, ch, ctx, rs, ds, isd)?;
        }
        Ok(())
    }
    rec(b, cs, 0, env.clone(), ctx, &mut rs, &mut ds, isd)?;
    if isd {
        let mut m = HashMap::new();
        for (k, v) in ds { m.insert(k.to_string(), v); }
        Ok(Value::Dict(m))
    } else { Ok(Value::List(rs)) }
}
fn apply_binop(op: BinOp, l: Value, r: Value) -> Result<Value, String> {
    match op {
        BinOp::Add => match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a + b)),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (Value::Int(a), Value::Float(b)) => Ok(Value::Float(a as f64 + b)),
            (Value::Float(a), Value::Int(b)) => Ok(Value::Float(a + b as f64)),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(a + &b)),
            (Value::Str(a), b) => Ok(Value::Str(a + &b.to_string())),
            (Value::List(mut a), Value::List(b)) => { a.extend(b); Ok(Value::List(a)) }
            _ => Err("add".into()),
        },
        BinOp::Sub => num2(l, r, |a, b| a - b, |a, b| a - b, "sub"),
        BinOp::Mul => match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a * b)),
            (Value::Str(s), Value::Int(n)) if n > 0 => Ok(Value::Str(s.repeat(n as usize))),
            _ => num2(l, r, |a, b| a * b, |a, b| a * b, "mul"),
        },
        BinOp::Div => {
            let bn = r.as_f64().ok_or("not num")?;
            if bn == 0.0 { return Err("div 0".into()); }
            Ok(Value::Float(l.as_f64().ok_or("not num")? / bn))
        }
        BinOp::FloorDiv => {
            let bn = r.as_f64().ok_or("not num")?;
            if bn == 0.0 { return Err("div 0".into()); }
            match (l, r) {
                (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a / b)),
                _ => Ok(Value::Float((l.as_f64().ok_or("not num")? / bn).floor())),
            }
        }
        BinOp::Mod => {
            let bn = r.as_f64().ok_or("not num")?;
            if bn == 0.0 { return Err("mod 0".into()); }
            match (l, r) {
                (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a % b)),
                _ => Ok(Value::Float(l.as_f64().ok_or("not num")? % bn)),
            }
        }
        BinOp::Pow => match (l, r) {
            (Value::Int(a), Value::Int(b)) if b >= 0 => {
                if b > 1000 { return Err("exp huge".into()); }
                Ok(Value::Int(a.pow(b as u32)))
            }
            _ => Ok(Value::Float(l.as_f64().ok_or("not num")?.powf(r.as_f64().ok_or("not num")?))),
        },
        BinOp::Eq => Ok(Value::Bool(values_equal(&l, &r))),
        BinOp::Ne => Ok(Value::Bool(!values_equal(&l, &r))),
        BinOp::Lt|BinOp::Gt|BinOp::Le|BinOp::Ge => {
            if let (Some(a), Some(b)) = (l.as_f64(), r.as_f64()) {
                Ok(Value::Bool(match op { BinOp::Lt => a < b, BinOp::Gt => a > b, BinOp::Le => a <= b, BinOp::Ge => a >= b, _ => false }))
            } else {
                let (a, b) = (l.to_string(), r.to_string());
                Ok(Value::Bool(match op { BinOp::Lt => a < b, BinOp::Gt => a > b, BinOp::Le => a <= b, BinOp::Ge => a >= b, _ => false }))
            }
        }
        BinOp::In|BinOp::NotIn => {
            let neg = matches!(op, BinOp::NotIn);
            let found = match &r {
                Value::List(list) => list.iter().any(|v| values_equal(v, &l)),
                Value::Str(s) => s.contains(&l.to_string()),
                Value::Dict(d) => d.contains_key(&l.to_string()),
                Value::Set(s) => s.contains(&l.to_string()),
                Value::Tuple(t) => t.iter().any(|v| values_equal(v, &l)),
                _ => false,
            };
            Ok(Value::Bool(if neg { !found } else { found }))
        }
        _ => Err("op".into()),
    }
}
fn num2(l: Value, r: Value, fi: fn(i64, i64) -> i64, ff: fn(f64, f64) -> f64, _c: &str) -> Result<Value, String> {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Ok(Value::Int(fi(a, b))),
        (Value::Float(a), Value::Float(b)) => Ok(Value::Float(ff(a, b))),
        (Value::Int(a), Value::Float(b)) => Ok(Value::Float(ff(a as f64, b))),
        (Value::Float(a), Value::Int(b)) => Ok(Value::Float(ff(a, b as f64))),
        _ => Err("not nums".into()),
    }
}
fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Int(x), Value::Float(y)) => (*x as f64) == *y,
        (Value::Float(x), Value::Int(y)) => *x == (*y as f64),
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Null, Value::Null) => true,
        (Value::List(x), Value::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| values_equal(a, b)),
        _ => false,
    }
}
fn is_empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Str(s) => s.is_empty() || s == "None" || s == "غير_معرف" || s == "اسم_غير_معرف",
        Value::List(l) => l.is_empty(),
        Value::Dict(d) => d.is_empty(),
        _ => false,
    }
}
fn iter_to_vec(v: &Value) -> Result<Vec<Value>, String> {
    match v {
        Value::List(l) => Ok(l.clone()),
        Value::Tuple(t) => Ok(t.clone()),
        Value::Str(s) => Ok(s.chars().map(|c| Value::Str(c.to_string())).collect()),
        Value::Dict(d) => Ok(d.keys().map(|k| Value::Str(k.clone())).collect()),
        Value::Set(s) => Ok(s.iter().map(|k| Value::Str(k.clone())).collect()),
        _ => Err("not iterable".into()),
    }
}
fn index_value(t: Value, i: Value) -> Result<Value, String> {
    match (t, i) {
        (Value::List(l), Value::Int(n)) => {
            let idx = if n < 0 { (l.len() as i64 + n) as usize } else { n as usize };
            l.get(idx).cloned().ok_or("idx out".into())
        }
        (Value::Tuple(t), Value::Int(n)) => {
            let idx = if n < 0 { (t.len() as i64 + n) as usize } else { n as usize };
            t.get(idx).cloned().ok_or("idx out".into())
        }
        (Value::Str(s), Value::Int(n)) => {
            let cs: Vec<char> = s.chars().collect();
            let idx = if n < 0 { (cs.len() as i64 + n) as usize } else { n as usize };
            cs.get(idx).map(|c| Value::Str(c.to_string())).ok_or("idx out".into())
        }
        (Value::Dict(d), k) => d.get(&k.to_string()).cloned().ok_or("key missing".into()),
        _ => Err("no index".into()),
    }
}
fn slice_value(t: Value, s: Option<i64>, e: Option<i64>, st: Option<i64>) -> Result<Value, String> {
    let step = st.unwrap_or(1);
    if step == 0 { return Err("step 0".into()); }
    match t {
        Value::List(l) => {
            let n = l.len() as i64;
            let (s, e) = compute_bounds(n, s, e, step);
            let mut o = Vec::new();
            let mut i = s;
            while (step > 0 && i < e) || (step < 0 && i > e) { o.push(l[i as usize].clone()); i += step; }
            Ok(Value::List(o))
        }
        Value::Str(st) => {
            let cs: Vec<char> = st.chars().collect();
            let n = cs.len() as i64;
            let (s, e) = compute_bounds(n, s, e, step);
            let mut o = String::new();
            let mut i = s;
            while (step > 0 && i < e) || (step < 0 && i > e) { o.push(cs[i as usize]); i += step; }
            Ok(Value::Str(o))
        }
        _ => Err("no slice".into()),
    }
}
fn compute_bounds(n: i64, s: Option<i64>, e: Option<i64>, step: i64) -> (i64, i64) {
    let s = match s { Some(x) => if x < 0 { (n + x).max(0) } else { x.min(n) }, None => if step > 0 { 0 } else { n - 1 } };
    let e = match e { Some(x) => if x < 0 { (n + x).max(0) } else { x.min(n) }, None => if step > 0 { n } else { -1 } };
    (s, e)
}
fn match_pattern(p: &Pattern, v: &Value, bs: &mut Vec<(String, Value)>) -> bool {
    match p {
        Pattern::Wild => true,
        Pattern::Var(n) => { bs.push((n.clone(), v.clone())); true }
        Pattern::Lit(e) => match e {
            Expr::Int(n) => matches!(v, Value::Int(x) if x == n),
            Expr::Float(f) => matches!(v, Value::Float(x) if x == f),
            Expr::Str(s) => matches!(v, Value::Str(x) if x == s),
            Expr::Bool(b) => matches!(v, Value::Bool(x) if x == b),
            Expr::Null => matches!(v, Value::Null),
            _ => false,
        },
        Pattern::Tuple(ps) => {
            if let Value::Tuple(t) = v {
                if t.len() != ps.len() { return false; }
                for (pt, tv) in ps.iter().zip(t) { if !match_pattern(pt, tv, bs) { return false; } }
                true
            } else if let Value::List(l) = v {
                if l.len() != ps.len() { return false; }
                for (pt, lv) in ps.iter().zip(l) { if !match_pattern(pt, lv, bs) { return false; } }
                true
            } else { false }
        }
    }
}
fn interpolate(s: &str, env: &Rc<RefCell<Env>>) -> String {
    let mut o = String::new();
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        if cs[i] == '{' {
            let mut inner = String::new();
            let mut j = i + 1;
            let mut found = false;
            while j < cs.len() {
                if cs[j] == '}' { found = true; break; }
                inner.push(cs[j]); j += 1;
            }
            if found {
                let k = inner.trim();
                if let Some(v) = env.borrow().lookup(k) { o.push_str(&v.to_string()); }
                else { o.push('{'); o.push_str(&inner); o.push('}'); }
                i = j + 1;
            } else { o.push(cs[i]); i += 1; }
        } else { o.push(cs[i]); i += 1; }
    }
    o
}
'''

LIB_RS = r'''use pyo3::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;
use std::cell::RefCell;

mod lexer;
mod ast;
mod parser;
mod value;
mod env;
mod eval;
mod shield;
mod detect;
mod split;

use lexer::Lexer;
use parser::Parser;
use env::Env;
use value::Value;
use eval::execute as eval_execute;

extern "C" {
    fn sum_squares_f64(d: *const f64, n: usize) -> f64;
    fn dot_product_f64(a: *const f64, b: *const f64, n: usize) -> f64;
    fn add_vec_f64(a: *const f64, b: *const f64, o: *mut f64, n: usize);
    fn mul_vec_f64(a: *const f64, b: *const f64, o: *mut f64, n: usize);
    fn sum_f64(d: *const f64, n: usize) -> f64;
    fn max_f64(d: *const f64, n: usize) -> f64;
    fn min_f64(d: *const f64, n: usize) -> f64;
}

#[pyfunction]
fn execute(code: &str, memory: HashMap<String, String>) -> PyResult<(String, HashMap<String, String>)> {
    let toks = Lexer::new(code).run().map_err(|e| pyo3::exceptions::PySyntaxError::new_err(e))?;
    let mut p = Parser::new(toks);
    let stmts = p.parse_program().map_err(|e| pyo3::exceptions::PySyntaxError::new_err(e))?;
    let env = Rc::new(RefCell::new(Env::new()));
    for (k, v) in memory { env.borrow_mut().assign(k, parse_mem(&v)); }
    let (_, out) = eval_execute(&stmts, &env).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
    let mut nm = HashMap::new();
    for (k, v) in &env.borrow().vars { nm.insert(k.clone(), v.to_string()); }
    Ok((out, nm))
}
fn parse_mem(s: &str) -> Value {
    if s == "true" { return Value::Bool(true); }
    if s == "false" { return Value::Bool(false); }
    if s == "null" || s == "None" { return Value::Null; }
    if let Ok(n) = s.parse::<i64>() { return Value::Int(n); }
    if let Ok(f) = s.parse::<f64>() { return Value::Float(f); }
    Value::Str(s.to_string())
}

#[pyfunction]
fn detect(code: &str) -> Option<String> { detect::detect_lang(code).map(|s| s.to_string()) }

#[pyfunction]
#[pyo3(signature = (text, delim=","))]
fn split_smart(text: &str, delim: &str) -> Vec<String> {
    split::split_smart_impl(text, delim.chars().next().unwrap_or(','))
}
#[pyfunction]
fn split_args(text: &str) -> Vec<String> { split::split_args_impl(text) }
#[pyfunction]
fn find_op(expr: &str, op: &str) -> i32 { split::find_op_impl(expr, op) }
#[pyfunction]
fn strip_comment(line: &str) -> String { split::strip_comment_impl(line) }
#[pyfunction]
fn split_nc(expr: &str) -> (String, Option<String>) { split::split_nc_impl(expr) }

#[pyfunction]
fn safe_arith<'py>(py: Python<'py>, expr: &str) -> PyResult<Bound<'py, PyAny>> {
    match shield::safe_arith_impl(expr) {
        Ok(v) => Ok(match v {
            shield::Val::Int(n) => n.into_py(py).into_bound(py),
            shield::Val::Float(f) => f.into_py(py).into_bound(py),
            shield::Val::Str(s) => s.into_py(py).into_bound(py),
            shield::Val::Bool(b) => b.into_py(py).into_bound(py),
        }),
        Err(e) => Err(pyo3::exceptions::PyValueError::new_err(e)),
    }
}

#[pyfunction]
fn sum_squares(v: Vec<f64>) -> f64 { unsafe { sum_squares_f64(v.as_ptr(), v.len()) } }
#[pyfunction]
fn dot_product(a: Vec<f64>, b: Vec<f64>) -> f64 {
    let n = a.len().min(b.len());
    unsafe { dot_product_f64(a.as_ptr(), b.as_ptr(), n) }
}
#[pyfunction]
fn add_vec(a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    let n = a.len().min(b.len());
    let mut o = vec![0.0; n];
    unsafe { add_vec_f64(a.as_ptr(), b.as_ptr(), o.as_mut_ptr(), n); }
    o
}
#[pyfunction]
fn mul_vec(a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    let n = a.len().min(b.len());
    let mut o = vec![0.0; n];
    unsafe { mul_vec_f64(a.as_ptr(), b.as_ptr(), o.as_mut_ptr(), n); }
    o
}
#[pyfunction]
fn sum_vec(v: Vec<f64>) -> f64 { unsafe { sum_f64(v.as_ptr(), v.len()) } }
#[pyfunction]
fn max_vec(v: Vec<f64>) -> f64 { unsafe { max_f64(v.as_ptr(), v.len()) } }
#[pyfunction]
fn min_vec(v: Vec<f64>) -> f64 { unsafe { min_f64(v.as_ptr(), v.len()) } }

#[pymodule]
fn overcaul_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(execute, m)?)?;
    m.add_function(wrap_pyfunction!(detect, m)?)?;
    m.add_function(wrap_pyfunction!(split_smart, m)?)?;
    m.add_function(wrap_pyfunction!(split_args, m)?)?;
    m.add_function(wrap_pyfunction!(find_op, m)?)?;
    m.add_function(wrap_pyfunction!(strip_comment, m)?)?;
    m.add_function(wrap_pyfunction!(split_nc, m)?)?;
    m.add_function(wrap_pyfunction!(safe_arith, m)?)?;
    m.add_function(wrap_pyfunction!(sum_squares, m)?)?;
    m.add_function(wrap_pyfunction!(dot_product, m)?)?;
    m.add_function(wrap_pyfunction!(add_vec, m)?)?;
    m.add_function(wrap_pyfunction!(mul_vec, m)?)?;
    m.add_function(wrap_pyfunction!(sum_vec, m)?)?;
    m.add_function(wrap_pyfunction!(max_vec, m)?)?;
    m.add_function(wrap_pyfunction!(min_vec, m)?)?;
    Ok(())
}
'''

SOURCES = {
    "Cargo.toml": CARGO_TOML,
    "pyproject.toml": PYPROJECT_TOML,
    "build.rs": BUILD_RS,
    "native/simd.h": SIMD_H,
    "native/simd.cpp": SIMD_CPP,
    "src/lexer.rs": LEXER_RS,
    "src/ast.rs": AST_RS,
    "src/value.rs": VALUE_RS,
    "src/env.rs": ENV_RS,
    "src/detect.rs": DETECT_RS,
    "src/split.rs": SPLIT_RS,
    "src/parser.rs": PARSER_RS,
    "src/shield.rs": SHIELD_RS,
    "src/eval.rs": EVAL_RS,
    "src/lib.rs": LIB_RS,
}

# ═══════════════════════════════════════════════════════════════════
#              BUILD LOGIC
# ═══════════════════════════════════════════════════════════════════
def _write_sources():
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    (CORE_DIR / "src").mkdir(exist_ok=True)
    (CORE_DIR / "native").mkdir(exist_ok=True)
    for rel, content in SOURCES.items():
        p = CORE_DIR / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content.lstrip("\n"), encoding="utf-8")
    print(f"  ✓ كتب {len(SOURCES)} ملف")

def _build_rust_core():
    print("═" * 60)
    print("  بناء Rust core")
    print("═" * 60)
    _write_sources()
    if not shutil.which("cargo"):
        print("\n❌ Rust غير مثبّت")
        print("  ثبّته: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh")
        print("  ثم: source $HOME/.cargo/env")
        return False
    try:
        import maturin
    except ImportError:
        print("  ⏳ تثبيت maturin...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "maturin"], check=True)
    print("  ⏳ بناء Rust core (2-5 دقائق)...")
    r = subprocess.run([sys.executable, "-m", "maturin", "develop", "--release"],
                       cwd=str(CORE_DIR))
    return r.returncode == 0


# ═══════════════════════════════════════════════════════════════════
#              PYTHON GLUE + WEB + EXTENSIONS + AI
# ═══════════════════════════════════════════════════════════════════
try:
    import overcaul_core as _rc
    _RUST = True
except ImportError:
    _rc = None
    _RUST = False


class WebServerManager:
    """خادم ويب مدمج يدعم route و serve و static و POST /exec."""

    def __init__(self, get_memory_fn, execute_fn=None):
        self.get_memory = get_memory_fn
        self.execute_fn = execute_fn
        self.exec_lock = threading.Lock()
        self.routes = {}
        self.static_dirs = []
        self.server = None
        self.thread = None
        self.host = "127.0.0.1"
        self.port = 8080

    def route(self, path, handler=None, method="GET"):
        norm_path = path if path.startswith("/") else f"/{path}"
        norm_method = method.upper()

        def decorator(fn):
            self.routes[(norm_method, norm_path)] = fn
            return fn

        if handler is not None:
            self.routes[(norm_method, norm_path)] = handler
            return handler
        return decorator

    def static(self, url_prefix, directory):
        prefix = "/" + url_prefix.strip("/")
        fs_dir = pathlib.Path(directory).resolve()
        fs_dir.mkdir(parents=True, exist_ok=True)
        self.static_dirs.append((prefix, fs_dir))
        return str(fs_dir)

    def _run_code(self, code: str):
        if not callable(self.execute_fn):
            raise RuntimeError("execute_fn غير مضبوط في WebServerManager")
        buf = io.StringIO()
        with self.exec_lock:
            with contextlib.redirect_stdout(buf):
                self.execute_fn(code)
        return buf.getvalue().rstrip()

    def serve(self, host="127.0.0.1", port=8080, background=True):
        self.host = host
        self.port = int(port)
        manager = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_json(self, code, payload):
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_bytes(self, code, content_type, data: bytes):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _read_json_body(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def _dispatch(self, method, body=None):
                parsed = urlparse(self.path)
                path = parsed.path

                if method == "POST" and path == "/exec":
                    if not isinstance(body, dict) or "code" not in body:
                        self._send_json(400, {"ok": False, "error": "الحقل 'code' مطلوب في JSON body"})
                        return
                    code = body["code"]
                    if not isinstance(code, str) or not code.strip():
                        self._send_json(400, {"ok": False, "error": "'code' يجب أن يكون نصاً غير فارغ"})
                        return
                    try:
                        output = manager._run_code(code)
                        self._send_json(200, {
                            "ok": True,
                            "output": output,
                            "memory": dict(manager.get_memory()),
                        })
                    except Exception as e:
                        self._send_json(500, {"ok": False, "error": str(e)})
                    return

                key = (method, path)
                if key in manager.routes:
                    handler = manager.routes[key]
                    ctx = {
                        "method": method,
                        "path": path,
                        "query": parsed.query,
                        "body": body,
                        "memory": dict(manager.get_memory()),
                    }
                    try:
                        res = handler(ctx) if callable(handler) else handler
                        if isinstance(res, dict):
                            self._send_json(200, res)
                        else:
                            self._send_bytes(200, "text/plain; charset=utf-8", str(res).encode("utf-8"))
                    except Exception as e:
                        self._send_json(500, {"error": str(e)})
                    return

                for prefix, fs_dir in manager.static_dirs:
                    rel_prefix = "/" if prefix == "/" else prefix + "/"
                    if path == prefix or path.startswith(rel_prefix):
                        rel = "" if path == prefix else path[len(rel_prefix):]
                        rel = rel or "index.html"
                        target = (fs_dir / rel).resolve()
                        if not str(target).startswith(str(fs_dir)):
                            self._send_json(403, {"error": "Forbidden"})
                            return
                        if target.is_file():
                            ctype = "text/html; charset=utf-8"
                            if target.suffix == ".css":
                                ctype = "text/css; charset=utf-8"
                            elif target.suffix == ".js":
                                ctype = "application/javascript; charset=utf-8"
                            elif target.suffix == ".json":
                                ctype = "application/json; charset=utf-8"
                            self._send_bytes(200, ctype, target.read_bytes())
                            return

                self._send_json(404, {"error": "Not Found", "path": path})

            def do_GET(self):
                self._dispatch("GET")

            def do_POST(self):
                try:
                    body = self._read_json_body()
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": f"JSON غير صالح: {e}"})
                    return
                self._dispatch("POST", body=body)

        if self.server is not None:
            self.stop()

        self.server = ThreadingHTTPServer((self.host, self.port), Handler)
        if background:
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            return f"http://{self.host}:{self.port}"
        self.server.serve_forever()
        return f"http://{self.host}:{self.port}"

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


class ExtensionRegistry:
    """إدارة التوسعات: register و parallel."""

    def __init__(self):
        self.commands = {}

    def register(self, name, fn):
        self.commands[name] = fn
        return fn

    def call(self, name, *args, **kwargs):
        if name not in self.commands:
            raise KeyError(f"الأمر غير مسجّل: {name}")
        return self.commands[name](*args, **kwargs)

    def parallel(self, tasks, max_workers=4):
        results = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {}
            for idx, task in enumerate(tasks):
                label, fn = task
                fut = pool.submit(fn)
                future_map[fut] = label or f"task_{idx}"
            for fut in as_completed(future_map):
                label = future_map[fut]
                try:
                    results[label] = fut.result()
                except Exception as e:
                    results[label] = f"[خطأ]: {e}"
        return results


class Bridge:
    RUNNERS = {
        "python": {"ext": ".py", "cmd": ["{python}", "{file}"]},
        "js": {"ext": ".js", "cmd": ["node", "{file}"]},
        "cpp": {"ext": ".cpp", "compile": ["g++", "-O3", "-std=c++17", "{file}", "-o", "{exe}"], "cmd": ["{exe}"]},
        "c": {"ext": ".c", "compile": ["gcc", "-O3", "{file}", "-o", "{exe}"], "cmd": ["{exe}"]},
        "rust": {"ext": ".rs", "compile": ["rustc", "-O", "{file}", "-o", "{exe}"], "cmd": ["{exe}"]},
        "go": {"ext": ".go", "cmd": ["go", "run", "{file}"]},
        "php": {"ext": ".php", "cmd": ["php", "{file}"]},
        "ruby": {"ext": ".rb", "cmd": ["ruby", "{file}"]},
        "lua": {"ext": ".lua", "cmd": ["lua", "{file}"]},
        "bash": {"ext": ".sh", "cmd": ["bash", "{file}"]},
    }
    ALIASES = {
        "بايثون": "python", "py": "python",
        "جافاسكريبت": "js", "javascript": "js", "node": "js",
        "سي_بلس_بلس": "cpp", "c++": "cpp", "cxx": "cpp",
        "سي": "c", "رست": "rust", "rs": "rust",
        "جو": "go", "golang": "go",
        "بي_اتش_بي": "php", "روبي": "ruby", "لوا": "lua", "باش": "bash", "sh": "bash",
        "ذكاء": "python", "ai": "python", "بيانات": "python",
        "سرعة": "cpp", "speed": "cpp", "واجهة": "js", "ui": "js",
    }

    def __init__(self):
        self.available = {}
        for lang, cmd in [("python", None), ("js", "node"), ("cpp", "g++"), ("c", "gcc"),
                          ("rust", "rustc"), ("go", "go"), ("php", "php"),
                          ("ruby", "ruby"), ("lua", "lua"), ("bash", "bash")]:
            if cmd is None or shutil.which(cmd):
                self.available[lang] = True

    def resolve(self, name):
        return self.ALIASES.get(name.strip().lower(), name.strip().lower())

    def run(self, lang_name, code, memory, timeout=15):
        lang = self.resolve(lang_name)
        if lang not in self.RUNNERS:
            return f"لغة غير معروفة: {lang}", {}
        if not self.available.get(lang):
            return f"اللغة '{lang}' غير مثبتة.", {}
        spec = self.RUNNERS[lang]
        synced = {}
        tag = f"[OverCaul::{lang}]"
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, f"unit{spec['ext']}")
            exe = os.path.join(td, "unit.exe" if os.name == "nt" else "unit")
            state = os.path.join(td, "state.json")
            with open(state, "w", encoding="utf-8") as f:
                json.dump(memory, f, ensure_ascii=False, default=str)
            header = self._header(lang, state, code)
            with open(src, "w", encoding="utf-8") as f:
                f.write(header + code)
            env = os.environ.copy()
            for k, v in memory.items():
                env[f"_OC_{k}"] = str(v)
            try:
                if "compile" in spec:
                    cc = [x.replace("{file}", src).replace("{exe}", exe) for x in spec["compile"]]
                    r = subprocess.run(cc, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", env=env, timeout=timeout)
                    if r.returncode != 0:
                        return f"{tag} خطأ ترجمة:\n{r.stderr.strip()}", {}
                cmd = [x.replace("{file}", src).replace("{exe}", exe).replace("{python}", sys.executable)
                       for x in spec["cmd"]]
                res = subprocess.run(cmd, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", env=env, timeout=timeout)
                if os.path.isfile(state):
                    try:
                        with open(state, "r", encoding="utf-8") as f:
                            u = json.load(f)
                            if isinstance(u, dict):
                                synced.update(u)
                    except json.JSONDecodeError:
                        pass
                out = []
                for line in res.stdout.splitlines():
                    if line.startswith("__OC_SYNC__:") and "=" in line:
                        k, v = line[len("__OC_SYNC__:"):].split("=", 1)
                        try:
                            synced[k.strip()] = json.loads(v.strip())
                        except Exception:
                            synced[k.strip()] = v.strip()
                    else:
                        out.append(f"{tag}: {line}")
                if res.returncode != 0 and res.stderr.strip():
                    out.append(f"{tag} خطأ: {res.stderr.strip()}")
                return "\n".join(out), synced
            except subprocess.TimeoutExpired:
                return f"{tag}: تجاوز الوقت.", {}
            except Exception as e:
                return f"{tag} خطأ: {e}", {}

    def _header(self, lang, state, code):
        s = json.dumps(state)
        if lang == "python":
            return (f"import json\ntry:\n    mem=json.load(open({s}))\nexcept: mem={{}}\n"
                    f"def get(k,d=None): return mem.get(k,d)\n"
                    f"def set(k,v): mem[k]=v; json.dump(mem, open({s},'w'), default=str)\n")
        if lang == "js":
            return (f"const _fs=require('fs');\nconst _SF={s};\nlet mem={{}};\ntry{{mem=JSON.parse(_fs.readFileSync(_SF,'utf8'));}}catch(e){{}}\n"
                    f"const get=(k,d=null)=>(k in mem?mem[k]:d);\n"
                    f"const set=(k,v)=>{{mem[k]=v;try{{_fs.writeFileSync(_SF,JSON.stringify(mem));}}catch(e){{}}}};\n")
        if lang == "cpp":
            return ('#include <iostream>\n#include <string>\n#include <cstdlib>\n'
                    'namespace _OC{inline std::string get(const std::string&k){const char*v=std::getenv(("_OC_"+k).c_str());return v?std::string(v):"";}'
                    'template<typename T> void set(const std::string&k,T v){std::cout<<"__OC_SYNC__:"<<k<<"="<<v<<std::endl;}}\n'
                    'using _OC::get;using _OC::set;\n')
        if lang == "c":
            return ('#include <stdio.h>\n#include <stdlib.h>\n'
                    'static inline const char*get(const char*k){static char b[1024];snprintf(b,1024,"_OC_%s",k);const char*v=getenv(b);return v?v:"";}\n'
                    'static inline void _si(const char*k,int v){printf("__OC_SYNC__:%s=%d\\n",k,v);}\n'
                    'static inline void _ss(const char*k,const char*v){printf("__OC_SYNC__:%s=%s\\n",k,v);}\n'
                    '#define set(k,v) _Generic((v),int:_si,double:_ss,char*:_ss,const char*:_ss)(k,v)\n')
        if lang == "rust":
            return ('fn get(k:&str)->String{std::env::var(format!("_OC_{}",k)).unwrap_or_default()}\n'
                    'fn set<T:std::fmt::Display>(k:&str,v:T){println!("__OC_SYNC__:{}={}",k,v);}\n')
        if lang == "go":
            if "package main" not in code:
                return ('package main\nimport("fmt";"os")\n'
                        'func get(k string)string{return os.Getenv("_OC_"+k)}\n'
                        'func set(k string,v interface{}){fmt.Printf("__OC_SYNC__:%s=%v\\n",k,v)}\n')
            return ""
        if lang == "php":
            return (f"<?php\n$_SF={s};\n$mem=file_exists($_SF)?json_decode(file_get_contents($_SF),true):[];\n"
                    f"function get($k,$d=null){{global $mem;return $mem[$k]??$d;}}\n"
                    f"function set($k,$v){{global $mem,$_SF;$mem[$k]=$v;file_put_contents($_SF,json_encode($mem));}}\n?>\n")
        if lang == "ruby":
            return (f"require 'json'\nSF={s}\nMEM=File.exist?(SF)?JSON.parse(File.read(SF)):{{}}\n"
                    f"def get(k,d=nil);MEM[k]||d;end\ndef set(k,v);MEM[k]=v;File.write(SF,JSON.dump(MEM));end\n")
        if lang == "bash":
            return 'oc_get(){ local v="_OC_$1"; echo "${!v}"; }\noc_set(){ echo "__OC_SYNC__:$1=$2"; }\n'
        if lang == "lua":
            return 'function get(k)\n  return os.getenv("_OC_"..k) or ""\nend\nfunction set(k,v)\n  print("__OC_SYNC__:"..k.."="..tostring(v))\nend\n'
        return ""


class AI:
    def __init__(self):
        self.api_key = os.environ.get("OV_CAUL_AI_KEY")
        self.provider = os.environ.get("OV_CAUL_AI_PROVIDER", "openai").lower()
        self.model = os.environ.get("OV_CAUL_AI_MODEL")
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
        self.local = self.api_key is None and self.provider != "ollama"

    def status(self):
        if self.local:
            return "🤖 AI: محلي (بلا API)"
        return f"🤖 AI: {self.provider} ({self.model or 'default'})"

    def _chat(self, system_prompt, user_prompt, max_tokens=700):
        if self.provider == "ollama":
            url = f"{self.ollama_url.rstrip('/')}/api/chat"
            payload = {
                "model": self.model or "llama3",
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("message", {}).get("content", "")
            except Exception as e:
                return f"[Ollama خطأ]: {e}"

        if not self.api_key:
            return None

        d = {
            "model": self.model or "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
        }
        r = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(d).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(r, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[AI خطأ]: {e}"

    def ask(self, q):
        ans = self._chat("أنت مساعد برمجي دقيق ومختصر.", q)
        if ans is not None:
            return ans
        return f"🤖 (محلي) لم أفهم: {q}\nضع OV_CAUL_AI_KEY=sk-... لتفعيل AI البعيد."

    def ai_explain(self, code, lang="عربي"):
        ans = self._chat(f"اشرح الكود البرمجي بوضوح وبإيجاز باللغة {lang}.", code)
        if ans is not None:
            return ans
        lines = [ln for ln in code.splitlines() if ln.strip()]
        return f"(شرح محلي) {len(lines)} سطر/أسطر. عيّن OV_CAUL_AI_KEY لشرح تفصيلي."

    def ai_fix(self, code, error=""):
        prompt = f"أصلح الكود التالي وأعد النسخة المصححة.\nالخطأ: {error}\n\n{code}"
        ans = self._chat("أنت مهندس مراجعة أكواد متخصص في إصلاح الأخطاء.", prompt)
        if ans is not None:
            return ans
        return f"(إصلاح محلي) راجع الأقواس والفاصلات في:\n{code}"

    def ai_translate(self, code, target_lang="python"):
        prompt = f"ترجم الكود التالي إلى {target_lang} مع الحفاظ على المنطق:\n\n{code}"
        ans = self._chat("أنت مترجم أكواد بين لغات البرمجة.", prompt)
        if ans is not None:
            return ans
        return f"(ترجمة محلية غير متاحة لـ {target_lang}). عيّن OV_CAUL_AI_KEY للترجمة."


class OverCaulPro:
    VERSION = "11.0 Polyglot"

    def __init__(self):
        self.memory = {}
        self.bridge = Bridge()
        self.ai = AI()
        self.web = WebServerManager(lambda: self.memory, execute_fn=self.execute)
        self.ext = ExtensionRegistry()
        self._register_defaults()

    def _register_defaults(self):
        self.ext.register("ping", lambda: "pong")
        self.ext.register("mem_keys", lambda: list(self.memory.keys()))

    # Web & Extensions API
    def route(self, path, handler=None, method="GET"):
        return self.web.route(path, handler=handler, method=method)

    def static(self, url_prefix, directory):
        return self.web.static(url_prefix, directory)

    def serve(self, host="127.0.0.1", port=8080, background=True):
        url = self.web.serve(host=host, port=port, background=background)
        self.memory["server_url"] = url
        return url

    def register(self, name, fn):
        return self.ext.register(name, fn)

    def parallel(self, tasks, max_workers=4):
        res = self.ext.parallel(tasks, max_workers=max_workers)
        self.memory["parallel_last"] = res
        return res

    # AI API
    def ai_explain(self, code, lang="عربي"):
        res = self.ai.ai_explain(code, lang=lang)
        self.memory["ai_last_explain"] = res
        return res

    def ai_fix(self, code, error=""):
        res = self.ai.ai_fix(code, error=error)
        self.memory["ai_last_fix"] = res
        return res

    def ai_translate(self, code, target_lang="python"):
        res = self.ai.ai_translate(code, target_lang=target_lang)
        self.memory["ai_last_translate"] = res
        return res

    def execute(self, code):
        segments = self._split_segments(code)
        for kind, lang, content in segments:
            if kind == "block":
                out, synced = self.bridge.run(lang, content, dict(self.memory))
                if out:
                    print(out)
                self.memory.update(synced)
            else:
                if not content.strip():
                    continue
                if _RUST:
                    try:
                        mem_str = {
                            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                            for k, v in self.memory.items()
                        }
                        out, new_mem = _rc.execute(content, mem_str)
                        if out:
                            print(out.rstrip())
                        for k, v in new_mem.items():
                            try:
                                self.memory[k] = json.loads(v)
                            except Exception:
                                self.memory[k] = v
                    except Exception as e:
                        print(f"[Rust]: {e}")
                else:
                    print("⚠ overcaul_core غير متوفر")

    def _split_segments(self, code):
        segments = []
        rest = []
        lines = code.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            m = re.match(r'^\s*(?:في|in)\s+([^\s:]+)\s*:\s*$', line)
            if m:
                if rest:
                    segments.append(("rust", None, "\n".join(rest)))
                    rest = []
                lang = m.group(1)
                bl = []
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    if nxt.strip() == "":
                        bl.append(nxt); i += 1; continue
                    if nxt.startswith(" ") or nxt.startswith("\t"):
                        bl.append(nxt); i += 1
                    else:
                        break
                segments.append(("block", lang, textwrap.dedent("\n".join(bl))))
            else:
                rest.append(line); i += 1
        if rest:
            segments.append(("rust", None, "\n".join(rest)))
        return segments

    def run(self, target):
        if isinstance(target, list):
            if not target:
                print("استخدام: python overcaul_all_in_one.py <file.oc>"); return
            path = target[0]
            if not os.path.isfile(path):
                print(f"[خطأ]: '{path}' غير موجود."); return
            with open(path, "r", encoding="utf-8") as f:
                code = f.read()
        elif isinstance(target, str) and os.path.isfile(target):
            with open(target, "r", encoding="utf-8") as f:
                code = f.read()
        else:
            code = str(target)
        t0 = time.perf_counter()
        try:
            self.execute(code)
        except Exception as e:
            print(f"[خطأ]: {e}")
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== [اكتمل التنفيذ في {ms:.2f} ms] ===")

    def repl(self):
        print(f"OverCaul Pro {self.VERSION}")
        print(f"Rust: {'✓' if _RUST else '✗'} | AI: {self.ai.status()}")
        print(
            "أوامر: :explain <كود> | :fix <كود> | :translate <لغة> <كود> | "
            ":serve [host] [port] | :stop | :static <prefix> <dir> | :routes | "
            ":post [path] [json|code] | :ml | :help | خروج\n"
        )

        def read_multiline(first_line: str) -> str:
            buf = [first_line] if first_line else []
            while True:
                try:
                    nxt = input("... ")
                except (KeyboardInterrupt, EOFError):
                    break
                if nxt.strip() == "":
                    break
                buf.append(nxt)
            return "\n".join(buf)

        while True:
            try:
                raw = input("OverCaul Pro> ")
                line = raw.strip()
                if not line:
                    continue
                if line.lower() in ("exit", "quit", "خروج"):
                    self.web.stop()
                    break

                if line in (":help", ":h"):
                    print(
                        "  :explain <كود>              شرح الكود بالذكاء الاصطناعي\n"
                        "  :fix <كود>                  إصلاح أخطاء الكود (اختياري: كود ||| خطأ)\n"
                        "  :translate <لغة> <كود>      ترجمة الكود إلى لغة أخرى\n"
                        "  :serve [host] [port]        تشغيل خادم الويب في الخلفية (افتراضي 127.0.0.1:8080)\n"
                        "  :stop                       إيقاف خادم الويب\n"
                        "  :static <prefix> <dir>      ربط مجلد ملفات ثابتة\n"
                        "  :routes                     عرض المسارات المسجلة\n"
                        "  :post [path] [json|code]    إرسال طلب POST تجريبي إلى خادم الويب المدمج\n"
                        "  :ml                         إدخال كود متعدد الأسطر (ينتهي بسطر فارغ)\n"
                    )
                    continue

                if line == ":routes":
                    if not self.web.routes:
                        print("لا توجد مسارات مسجلة.")
                    else:
                        for (method, path) in sorted(self.web.routes.keys()):
                            print(f"  {method} {path}")
                    continue

                if line == ":stop":
                    self.web.stop()
                    print("تم إيقاف خادم الويب.")
                    continue

                if line.startswith(":static"):
                    parts = line.split(maxsplit=2)
                    if len(parts) < 3:
                        print("الاستخدام: :static <prefix> <dir>")
                    else:
                        registered = self.static(parts[1], parts[2])
                        print(f"تم ربط {parts[1]} -> {registered}")
                    continue

                if line.startswith(":serve"):
                    parts = line.split()
                    host = "127.0.0.1"
                    port = 8080
                    if len(parts) == 2:
                        if parts[1].isdigit():
                            port = int(parts[1])
                        else:
                            host = parts[1]
                    elif len(parts) >= 3:
                        host = parts[1]
                        port = int(parts[2]) if parts[2].isdigit() else 8080
                    url = self.serve(host=host, port=port, background=True)
                    print(f"خادم الويب يعمل على: {url}")
                    continue

                if line.startswith(":explain"):
                    code = line[len(":explain"):].strip() or read_multiline("")
                    if not code.strip():
                        print("الاستخدام: :explain <كود>")
                        continue
                    print(self.ai_explain(code))
                    continue

                if line.startswith(":fix"):
                    code = line[len(":fix"):].strip() or read_multiline("")
                    if not code.strip():
                        print("الاستخدام: :fix <كود>")
                        continue
                    err = ""
                    if "|||" in code:
                        code, err = [x.strip() for x in code.split("|||", 1)]
                    print(self.ai_fix(code, error=err))
                    continue

                if line.startswith(":translate"):
                    rest = line[len(":translate"):].strip()
                    parts = rest.split(maxsplit=1)
                    if len(parts) < 2:
                        print("الاستخدام: :translate <لغة> <كود>")
                        continue
                    target_lang, code = parts[0], parts[1].strip() or read_multiline("")
                    print(self.ai_translate(code, target_lang=target_lang))
                    continue

                if line.startswith(":post"):
                    rest = line[len(":post"):].strip()
                    path = "/exec"
                    payload = {"code": "اطبع 1 + 1"}
                    if rest:
                        parts = rest.split(maxsplit=1)
                        if parts[0].startswith("/"):
                            path = parts[0]
                            body_raw = parts[1].strip() if len(parts) > 1 else ""
                        else:
                            body_raw = rest
                        if body_raw:
                            try:
                                parsed = json.loads(body_raw)
                                payload = parsed if isinstance(parsed, dict) else {"data": parsed}
                            except json.JSONDecodeError:
                                payload = {"code": body_raw}
                    host = getattr(self.web, "host", "127.0.0.1")
                    port = getattr(self.web, "port", 8080)
                    url = f"http://{host}:{port}{path}"
                    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    req = urllib.request.Request(
                        url,
                        data=raw_body,
                        method="POST",
                        headers={"Content-Type": "application/json; charset=utf-8"},
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            text = resp.read().decode("utf-8", errors="replace")
                            try:
                                pretty = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                            except json.JSONDecodeError:
                                pretty = text
                            print(f"HTTP {resp.status} <- {url}\n{pretty}")
                    except urllib.error.HTTPError as e:
                        err_body = e.read().decode("utf-8", errors="replace")
                        print(f"HTTP {e.code} <- {url}\n{err_body}")
                    except Exception as e:
                        print(f"[خطأ :post]: {e}")
                    continue

                if line == ":ml":
                    code = read_multiline("")
                    if code.strip():
                        self.execute(code)
                    continue

                self.execute(raw)
            except (KeyboardInterrupt, EOFError):
                self.web.stop()
                break


# ═══════════════════════════════════════════════════════════════════
#              DEMO
# ═══════════════════════════════════════════════════════════════════
DEMO = '''
# code 1 — OOP
صنف Animal:
    دالة __init__(self, name):
        self.name = name
    دالة speak(self):
        ارجع "..."

صنف Dog(Animal):
    دالة speak(self):
        ارجع self.name + " woof"

الكلب = Dog("Rex")
اطبع الكلب.speak()

# code 2 — Comprehensions
الأرقام = [1, 2, 3, 4, 5]
المربعات = [x * x for x in الأرقام]
اطبع "المربعات: {المربعات}"

# code 3 — بايثون
العدد = 15
في بايثون:
    set("double", get("العدد") * 2)
    print("Python: الضعف =", get("double"))

# code 4 — جافاسكريبت
في جافاسكريبت:
    set("triple", get("double") * 1.5)
    console.log("JS: الثلاثي =", get("triple"))

اطبع "النتيجة: {triple}"

# code 5 — SIMD
اطبع "sum_squares(1..5):", sum_squares([1.0, 2.0, 3.0, 4.0, 5.0])

# code 6 — ??
المستخدم = اسم_غير_معرف ?? "زائر"
اطبع "مرحباً {المستخدم}!"
'''


# ═══════════════════════════════════════════════════════════════════
#              ENTRY POINT
# ═══════════════════════════════════════════════════════════════════
def ensure_built():
    if _RUST:
        return True
    print("📦 Rust core غير مبني — البناء الآن...\n")
    ok = _build_rust_core()
    if not ok:
        print("\n❌ فشل البناء — راجع الأخطاء أعلاه.")
        return False
    print("\n✅ البناء اكتمل! أعد التشغيل:")
    print("   python overcaul_all_in_one.py")
    return False


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--build":
        ok = _build_rust_core()
        sys.exit(0 if ok else 1)

    if not ensure_built():
        sys.exit(1)

    oc = OverCaulPro()
    oc.route("/health", lambda ctx: {"status": "ok", "memory_keys": list(ctx["memory"].keys())})
    oc.register("double", lambda x: x * 2)

    if len(sys.argv) > 1 and sys.argv[1] == "--repl":
        oc.repl()
    elif len(sys.argv) > 1:
        oc.run(sys.argv[1:])
    else:
        oc.run(DEMO)
        print("AI Explain:", oc.ai_explain("x = [1, 2, 3]\nprint(sum(x))"))
        print("AI Fix:", oc.ai_fix("print('hi'", "unclosed parenthesis"))
        print("AI Translate:", oc.ai_translate("x = [1, 2, 3]", "rust"))


if __name__ == "__main__":
    main()
