#!/usr/bin/env python3
"""
Arrow Lang v0.4 — A small programming language.

Features:
    - Variables with <- assignment
    - Arithmetic, comparisons, logical operators
    - If/else, while loops
    - Named functions, arrow functions, closures, recursion
    - Arrays: [1, 2, 3], index access/assign, len/push/pop
    - Structs: {name: "Alice", age: 30}, dot access/assign
"""

import os
import sys
from enum import Enum, auto
from dataclasses import dataclass
from typing import Any


# ─────────────────────────────────────────────
#  TOKENS
# ─────────────────────────────────────────────
class TokenType(Enum):
    NUMBER    = auto()
    STRING    = auto()
    IDENT     = auto()
    BOOL      = auto()
    NONE      = auto()

    PLUS      = auto()  # +
    MINUS     = auto()  # -
    STAR      = auto()  # *
    SLASH     = auto()  # /
    PERCENT   = auto()  # %
    ARROW     = auto()  # <-
    FAT_ARROW = auto()  # =>
    MATCH     = auto()  # match keyword
    EQ        = auto()  # =
    NEQ       = auto()  # !=
    LT        = auto()  # <
    GT        = auto()  # >
    LTE       = auto()  # <=
    GTE       = auto()  # >=
    AND       = auto()  # &&
    OR        = auto()  # ||
    PIPE      = auto()  # |
    NOT       = auto()  # !
    AMP       = auto()  # &
    DOT       = auto()  # .
    COLON     = auto()  # :

    LPAREN    = auto()  # (
    RPAREN    = auto()  # )
    LBRACE    = auto()  # {
    RBRACE    = auto()  # }
    LBRACKET  = auto()  # [
    RBRACKET  = auto()  # ]
    SEMI      = auto()  # ;
    COMMA     = auto()  # ,

    IF        = auto()
    ELSE      = auto()
    WHILE     = auto()
    FOR       = auto()
    IN        = auto()
    PRINT     = auto()
    FN        = auto()
    RETURN    = auto()
    IMPORT    = auto()
    VAR       = auto()

    EOF       = auto()


@dataclass
class Token:
    type: TokenType
    value: Any
    line: int
    col: int

    def __repr__(self):
        return f"Token({self.type.name}, {self.value!r})"


# ─────────────────────────────────────────────
#  LEXER
# ─────────────────────────────────────────────
KEYWORDS = {
    "match": TokenType.MATCH,
    "if": TokenType.IF, "else": TokenType.ELSE, "while": TokenType.WHILE,
    "for": TokenType.FOR, "in": TokenType.IN,
    "print": TokenType.PRINT, "fn": TokenType.FN, "return": TokenType.RETURN,
    "true": TokenType.BOOL, "false": TokenType.BOOL, "none": TokenType.NONE,
    "import": TokenType.IMPORT,
    "var": TokenType.VAR,
}
_KEYWORD_TYPES = frozenset(KEYWORDS.values())


def _keyword_word(tok) -> str | None:
    if tok.type == TokenType.BOOL:
        return "true" if tok.value else "false"
    if tok.type in _KEYWORD_TYPES:
        return tok.value
    return None


class LexerError(Exception):
    pass


class Lexer:
    def __init__(self, source: str):
        self.source = source
        self.pos = 0
        self.line = 1
        self.col = 1

    def _advance(self):
        ch = self.source[self.pos]
        self.pos += 1
        if ch == '\n':
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _peek(self, offset=0):
        i = self.pos + offset
        return self.source[i] if i < len(self.source) else '\0'

    def _skip_whitespace_and_comments(self):
        while self.pos < len(self.source):
            ch = self._peek()
            if ch in ' \t\r\n':
                self._advance()
            elif ch == '/' and self._peek(1) == '/':
                while self.pos < len(self.source) and self._peek() != '\n':
                    self._advance()
            else:
                break

    def tokenize(self) -> list[Token]:
        tokens = []
        while self.pos < len(self.source):
            self._skip_whitespace_and_comments()
            if self.pos >= len(self.source):
                break

            ch = self._peek()
            line, col = self.line, self.col

            if ch.isdigit():
                tokens.append(self._read_number())
            elif ch == '"':
                tokens.append(self._read_string())
            elif ch.isalpha() or ch == '_':
                tokens.append(self._read_ident())

            # Two-character operators
            elif ch == '<' and self._peek(1) == '-':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.ARROW, '<-', line, col))
            elif ch == '=' and self._peek(1) == '>':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.FAT_ARROW, '=>', line, col))
            elif ch == '<' and self._peek(1) == '=':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.LTE, '<=', line, col))
            elif ch == '>' and self._peek(1) == '=':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.GTE, '>=', line, col))
            elif ch == '!' and self._peek(1) == '=':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.NEQ, '!=', line, col))
            elif ch == '&' and self._peek(1) == '&':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.AND, '&&', line, col))
            elif ch == '|' and self._peek(1) == '|':
                self._advance(); self._advance()
                tokens.append(Token(TokenType.OR, '||', line, col))
            elif ch == '&':
                self._advance()
                tokens.append(Token(TokenType.AMP, '&', line, col))
            elif ch == '|':
                self._advance()
                tokens.append(Token(TokenType.PIPE, '|', line, col))

            # Single-character tokens
            elif ch == '+': self._advance(); tokens.append(Token(TokenType.PLUS,     '+', line, col))
            elif ch == '-': self._advance(); tokens.append(Token(TokenType.MINUS,    '-', line, col))
            elif ch == '*': self._advance(); tokens.append(Token(TokenType.STAR,     '*', line, col))
            elif ch == '/': self._advance(); tokens.append(Token(TokenType.SLASH,    '/', line, col))
            elif ch == '%': self._advance(); tokens.append(Token(TokenType.PERCENT,  '%', line, col))
            elif ch == '<': self._advance(); tokens.append(Token(TokenType.LT,       '<', line, col))
            elif ch == '>': self._advance(); tokens.append(Token(TokenType.GT,       '>', line, col))
            elif ch == '!': self._advance(); tokens.append(Token(TokenType.NOT,      '!', line, col))
            elif ch == '=': self._advance(); tokens.append(Token(TokenType.EQ,       '=', line, col))
            elif ch == '.': self._advance(); tokens.append(Token(TokenType.DOT,      '.', line, col))
            elif ch == ':': self._advance(); tokens.append(Token(TokenType.COLON,    ':', line, col))
            elif ch == '(': self._advance(); tokens.append(Token(TokenType.LPAREN,   '(', line, col))
            elif ch == ')': self._advance(); tokens.append(Token(TokenType.RPAREN,   ')', line, col))
            elif ch == '{': self._advance(); tokens.append(Token(TokenType.LBRACE,   '{', line, col))
            elif ch == '}': self._advance(); tokens.append(Token(TokenType.RBRACE,   '}', line, col))
            elif ch == '[': self._advance(); tokens.append(Token(TokenType.LBRACKET, '[', line, col))
            elif ch == ']': self._advance(); tokens.append(Token(TokenType.RBRACKET, ']', line, col))
            elif ch == ';': self._advance(); tokens.append(Token(TokenType.SEMI,     ';', line, col))
            elif ch == ',': self._advance(); tokens.append(Token(TokenType.COMMA,    ',', line, col))

            else:
                raise LexerError(f"Unexpected character '{ch}' at line {line}, col {col}")

        tokens.append(Token(TokenType.EOF, None, self.line, self.col))
        return tokens

    def _read_number(self) -> Token:
        line, col = self.line, self.col
        start = self.pos
        while self.pos < len(self.source) and (self._peek().isdigit() or self._peek() == '.'):
            self._advance()
        text = self.source[start:self.pos]
        value = float(text) if '.' in text else int(text)
        return Token(TokenType.NUMBER, value, line, col)

    def _read_string(self) -> Token:
        line, col = self.line, self.col
        self._advance()
        chars = []
        while self.pos < len(self.source) and self._peek() != '"':
            ch = self._advance()
            if ch == '\\':
                nxt = self._advance()
                escape = {'n': '\n', 't': '\t', '\\': '\\', '"': '"'}
                chars.append(escape.get(nxt, nxt))
            else:
                chars.append(ch)
        if self.pos >= len(self.source):
            raise LexerError(f"Unterminated string at line {line}, col {col}")
        self._advance()
        return Token(TokenType.STRING, ''.join(chars), line, col)

    def _read_ident(self) -> Token:
        line, col = self.line, self.col
        start = self.pos
        while self.pos < len(self.source) and (self._peek().isalnum() or self._peek() == '_'):
            self._advance()
        text = self.source[start:self.pos]
        if text in KEYWORDS:
            tt = KEYWORDS[text]
            value = (text == "true") if tt == TokenType.BOOL else text
            return Token(tt, value, line, col)
        return Token(TokenType.IDENT, text, line, col)


# ─────────────────────────────────────────────
#  AST NODES
# ─────────────────────────────────────────────
@dataclass
class NumberLit:
    value: float | int

@dataclass
class StringLit:
    value: str

@dataclass
class BoolLit:
    value: bool

@dataclass
class NoneLit:
    # The `none` literal expression. Evaluates to
    # Python None; classified as kind "none" everywhere.
    pass

@dataclass
class Identifier:
    name: str

@dataclass
class ArrayLit:
    elements: list

@dataclass
class StructLit:
    """Struct literal: {key: value, key: value, ...}"""
    fields: list  # list of (name_str, expr) tuples

@dataclass
class IndexExpr:
    obj: Any
    index: Any

@dataclass
class DotExpr:
    """Field access: expr.field_name"""
    obj: Any
    field: str

@dataclass
class IndexAssign:
    obj: Any
    index: Any
    value: Any

@dataclass
class DotAssign:
    """Field assignment: expr.field <- value;"""
    obj: Any
    field: str
    value: Any

@dataclass
class BinOp:
    op: str
    left: Any
    right: Any

@dataclass
class UnaryOp:
    op: str
    operand: Any
    line: int = 0
    col: int = 0

@dataclass
class DerefAssign:
    """Store through a pointer: *target <- value;"""
    target: Any
    value: Any

@dataclass
class Assignment:
    name: str
    expr: Any
    is_decl: bool = False  # True when introduced via `var`
    line: int = 0
    col: int = 0
    type_kind: str = ""  # annotation kind head ("" = unannotated)
    type_sig: Any = None  # (param kinds, return kind) when the annotation is a fn type
    type_spec: Any = None   # the annotation as written (see _parse_type_kind)
    type_tests: Any = None  # union annotation: its members as tests (see union_tests)

@dataclass
class PrintStmt:
    expr: Any

@dataclass
class MatchArm:
    ptype_kind: str
    name: str | None
    body: list
    lit_kind: str | None = None
    lit_val: Any = None
    pfields: list | None = None
    pspec: Any = None           # the pattern's type as written (a spec member)
    pfield_kinds: Any = None    # struct pattern: field -> kinds it holds, None = any

@dataclass
class MatchStmt:
    scrutinee: Any
    arms: list

@dataclass
class MatchExprArm:
    ptype_kind: str
    name: str | None
    value: Any
    lit_kind: str | None = None
    lit_val: Any = None
    pfields: list | None = None
    pspec: Any = None
    pfield_kinds: Any = None

@dataclass
class MatchExpr:
    scrutinee: Any
    arms: list

@dataclass
class IfStmt:
    condition: Any
    then_body: list
    else_body: list | None

@dataclass
class WhileStmt:
    condition: Any
    body: list

@dataclass
class ForInStmt:
    """For-in loop: for (var in iterable) { body }"""
    var_name: str
    iterable: Any
    body: list

@dataclass
class Block:
    statements: list

@dataclass
class Program:
    statements: list
    type_uses: list = None

@dataclass
class FnDecl:
    name: str
    params: list[str]
    body: list
    param_kinds: list = None   # per-param annotation kind heads
    ret_kind: str = ""     # return annotation kind head
    tparams: list = None
    param_sigs: list = None    # per-param fn signature, None unless the param is fn-typed
    ret_sig: Any = None        # fn signature of the return, None unless fn-typed
    param_specs: list = None   # per-param annotation as written
    ret_spec: Any = None
    param_tests: list = None   # per-param union tests, None unless the param is a union
    ret_tests: Any = None

@dataclass
class ArrowFn:
    params: list[str]
    body: Any
    param_kinds: list = None   # per-param annotation kind heads
    param_sigs: list = None    # per-param fn signature, None unless the param is fn-typed
    ret_sig: Any = None        # fn signature of the return, None unless fn-typed
    ret_kind: str = ""     # return annotation kind head
    param_specs: list = None   # per-param annotation as written
    ret_spec: Any = None
    param_tests: list = None   # per-param union tests, None unless the param is a union
    ret_tests: Any = None

@dataclass
class ReturnStmt:
    expr: Any

@dataclass
class CallExpr:
    callee: Any
    args: list

@dataclass
class ImportStmt:
    """`import "path";` — namespace name defaults to basename of path.
    `items` lists destructured (name, bound_as) pairs from an optional
    `{a, b as c}` clause; empty when the clause is absent."""
    path: str
    name: str
    items: list = None
    line: int = 0
    col: int = 0


@dataclass
class TypeDecl:
    """`type Name <- Type;` — structural alias. rhs_kind is the parsed
    kind head (a builtin, or another type name pending resolution);
    rhs_pfields carries struct field names for match dispatch."""
    name: str
    rhs_kind: str
    rhs_pfields: Any
    line: int = 0
    col: int = 0
    tparams: list = None
    type_uses: list = None     # TypeUse records inside the right-hand side
    rhs_sig: Any = None        # (param kinds, return kind) for a fn type alias
    rhs_spec: Any = None       # the right-hand side as written (a type spec)


@dataclass
class TypeUse:
    """A type name with arguments, as written: Ok<int>."""
    name: str
    args: list          # nested TypeUse or bare names (str)
    line: int
    col: int


# ─────────────────────────────────────────────
#  PARSER
# ─────────────────────────────────────────────
class ParseError(Exception):
    pass


class Parser:
    # Sync points for statement-level error recovery — mirror compiler.arrow's
    # `sync_to_stmt_boundary`. SEMI ends a statement; RBRACE ends a block;
    # the top-level keywords start a fresh statement.
    _SYNC_STARTERS = frozenset({
        TokenType.FN, TokenType.IF, TokenType.WHILE, TokenType.FOR,
        TokenType.RETURN, TokenType.PRINT, TokenType.IMPORT,
        TokenType.VAR, TokenType.MATCH,
    })

    def __init__(self, tokens: list[Token], src_file: str = "<unknown>"):
        self.tokens = tokens
        self.pos = 0
        # Accumulated parse errors for batch reporting. `parse()` returns
        # the program AND this list, so callers can decide whether to halt.
        self.errors: list[str] = []
        self.src_file = src_file
        # See compiler.arrow's panic_mode: once one error fires in a
        # statement we suppress follow-on errors until the recovery resyncs.
        self._panic = False
        self.type_uses: list = []      # every Name<...> written in this file
        self._tparams: list = []       # type parameters in scope
        # The type last parsed, as written (see _parse_type_kind): one
        # member, a whole annotation, one type argument, an argument list.
        self._spec_member: Any = "any"
        self._ann_spec: list = ["any"]
        self._arg_spec: list = ["any"]
        self._arg_specs: list = []
        self._last_fn_sig = None       # signature of the fn type parsed last

    def _record_error(self, msg: str, line: int, col: int):
        if self._panic:
            return
        self.errors.append(f"{self.src_file}:{line}:{col}: parse error: {msg}")
        self._panic = True

    def _sync(self):
        """Advance to a statement boundary so we can resume cleanly."""
        while self._current().type not in (
            TokenType.EOF, TokenType.SEMI, TokenType.RBRACE
        ) and self._current().type not in self._SYNC_STARTERS:
            self.pos += 1
        if self._current().type == TokenType.SEMI:
            self.pos += 1

    def _current(self) -> Token:
        return self.tokens[self.pos]

    def _eat(self, tt: TokenType) -> Token:
        tok = self._current()
        if tok.type != tt:
            raise ParseError(
                f"expected {tt.name}, got {tok.type.name} ({tok.value!r}) "
                f"at line {tok.line}, col {tok.col}")
        self.pos += 1
        return tok

    def _eat_name(self, role: str) -> Token:
        """A keyword in a name slot is consumed as the name so the statement
        parses to its end and records one error."""
        tok = self._current()
        if tok.type == TokenType.IDENT:
            self.pos += 1
            return tok
        word = _keyword_word(tok)
        if word is None:
            raise ParseError(
                f"expected IDENT, got {tok.type.name} ({tok.value!r}) "
                f"at line {tok.line}, col {tok.col}")
        self._record_error(
            f"'{word}' is a keyword and cannot be used as a {role} name",
            tok.line, tok.col)
        self.pos += 1
        return Token(TokenType.IDENT, word, tok.line, tok.col)

    def _peek_is_name(self, offset: int) -> bool:
        i = self.pos + offset
        if i >= len(self.tokens):
            return False
        t = self.tokens[i].type
        return t == TokenType.IDENT or t in _KEYWORD_TYPES

    def _match(self, *types: TokenType) -> Token | None:
        if self._current().type in types:
            tok = self._current()
            self.pos += 1
            return tok
        return None

    def _peek_type(self, offset=0) -> TokenType:
        i = self.pos + offset
        return self.tokens[i].type if i < len(self.tokens) else TokenType.EOF

    # ── Grammar ──────────────────────────────

    def parse(self) -> Program:
        stmts = []
        while self._current().type != TokenType.EOF:
            # A stray close-brace at top level is recovery residue: the
            # enclosing block was abandoned mid-parse because of an earlier
            # error. Skipping silently avoids cascading a confusing
            # "unexpected RBRACE" on top of the real diagnostic.
            if self._current().type == TokenType.RBRACE:
                self.pos += 1
                continue
            start_pos = self.pos
            self._panic = False
            try:
                cur = self._current()
                if (cur.type == TokenType.IDENT and cur.value == "type"
                        and self._peek_is_name(1)
                        and self._peek_type(2) in (TokenType.ARROW, TokenType.LT)):
                    stmts.append(self._type_decl())
                else:
                    stmts.append(self._statement())
            except ParseError as e:
                tok = self._current()
                msg = str(e)
                if " at line " in msg:
                    msg = msg.rsplit(" at line ", 1)[0]
                self._record_error(msg, tok.line, tok.col)
                if self.pos == start_pos:
                    self.pos += 1
                self._sync()
        return Program(stmts, type_uses=self.type_uses)

    def _statement(self):
        tok = self._current()

        if tok.type == TokenType.FN:
            return self._fn_decl()
        if tok.type == TokenType.RETURN:
            return self._return_stmt()
        if tok.type == TokenType.IF:
            return self._if_stmt()
        if tok.type == TokenType.WHILE:
            return self._while_stmt()
        if tok.type == TokenType.MATCH:
            return self._match_stmt()
        if tok.type == TokenType.FOR:
            return self._for_in_stmt()
        if tok.type == TokenType.PRINT:
            return self._print_stmt()
        if tok.type == TokenType.IMPORT:
            return self._import_stmt()
        if tok.type == TokenType.VAR:
            return self._var_decl()
        if tok.type == TokenType.LBRACE:
            # Distinguish block from struct literal used as expression stmt
            if self._is_struct_literal():
                expr = self._expression()
                self._eat(TokenType.SEMI)
                return expr
            return self._block()

        # Assignment: ident <- expr;
        if tok.type == TokenType.IDENT:
            if self._peek_type(1) == TokenType.ARROW:
                return self._assignment()
            if self._peek_type(1) == TokenType.COLON:
                return self._type_without_var()
            # index/dot assignment: ident[...] <- ... OR ident.field <- ...
            if self._peek_type(1) in (TokenType.LBRACKET, TokenType.DOT):
                return self._try_postfix_assignment()

        if tok.type in (TokenType.STAR, TokenType.LPAREN):
            return self._target_assignment()

        # Expression statement
        expr = self._expression()
        self._eat(TokenType.SEMI)
        return expr

    def _is_struct_literal(self) -> bool:
        """Look ahead to distinguish { key: val } from { stmts }."""
        # { } is an empty struct
        if self._peek_type(1) == TokenType.RBRACE:
            return True
        # { IDENT : ... } is a struct (a keyword in the key slot too — it
        # is reported as one by the key parser)
        if (self._peek_is_name(1) and
                self._peek_type(2) == TokenType.COLON):
            return True
        # { STRING : ... } is also a struct
        if (self._peek_type(1) == TokenType.STRING and
                self._peek_type(2) == TokenType.COLON):
            return True
        return False

    def _try_postfix_assignment(self):
        """Parse: ident.field <- val; or ident[idx] <- val; or expr stmt."""
        expr = self._expression()

        if self._current().type == TokenType.ARROW:
            self._eat(TokenType.ARROW)
            value = self._expression()
            self._eat(TokenType.SEMI)
            if isinstance(expr, IndexExpr):
                return IndexAssign(expr.obj, expr.index, value)
            elif isinstance(expr, DotExpr):
                return DotAssign(expr.obj, expr.field, value)
            else:
                raise ParseError("Invalid assignment target")

        self._eat(TokenType.SEMI)
        return expr

    def _target_assignment(self):
        """A statement that starts with `*` or `(`: a store through a pointer
        (`*p <- v;`), into a field (`(*p).x <- v;`) or into an element when
        `<-` follows such a target; an expression statement otherwise."""
        expr = self._expression()
        is_deref = isinstance(expr, UnaryOp) and expr.op == '*'
        if self._current().type == TokenType.ARROW \
                and (is_deref or isinstance(expr, (IndexExpr, DotExpr))):
            self._eat(TokenType.ARROW)
            value = self._expression()
            self._eat(TokenType.SEMI)
            if is_deref:
                return DerefAssign(expr.operand, value)
            if isinstance(expr, IndexExpr):
                return IndexAssign(expr.obj, expr.index, value)
            return DotAssign(expr.obj, expr.field, value)
        self._eat(TokenType.SEMI)
        return expr

    def _block(self) -> Block:
        self._eat(TokenType.LBRACE)
        stmts = []
        while self._current().type != TokenType.RBRACE:
            stmts.append(self._statement())
        self._eat(TokenType.RBRACE)
        return Block(stmts)

    def _skip_type_ann(self):
        """Parse and discard a type annotation. Supports: int, str, [int], [[str]], {x: int, y: int}, ..."""
        if self._current().type == TokenType.LPAREN:
            self._parse_type_kind()
        elif self._current().type == TokenType.LBRACKET:
            self._eat(TokenType.LBRACKET)
            self._skip_type_ann()
            self._eat(TokenType.RBRACKET)
        elif self._current().type == TokenType.LBRACE:
            # Struct type: {name: type, name: type, ...}
            self._eat(TokenType.LBRACE)
            if self._current().type != TokenType.RBRACE:
                self._eat_name("field")           # field name
                self._eat(TokenType.COLON)
                self._skip_type_ann()             # field type
                while self._match(TokenType.COMMA):
                    if self._current().type == TokenType.RBRACE:
                        break  # trailing comma
                    self._eat_name("field")
                    self._eat(TokenType.COLON)
                    self._skip_type_ann()
            self._eat(TokenType.RBRACE)
        elif self._current().type == TokenType.NONE:
            self.pos += 1
        else:
            ntok = self._current()
            name = self._eat_name("type").value
            if self._match(TokenType.DOT):
                name = name + "." + self._eat_name("type").value
            self._type_args(name, ntok.line, ntok.col)
        while self._match(TokenType.PIPE):
            self._skip_type_ann()

    def _type_ann_type(self):
        """A type annotation as a kind head, or as its signature when it
        is a fn type (a nested fn type keeps its own signature)."""
        kind = self._type_ann_kind()
        if kind == "fn":
            return self._last_fn_sig
        return kind

    def _type_ann_kind(self) -> str:
        """Parse a type annotation (consuming exactly what _skip_type_ann
        would) and return its kind head for the runtime kind checks: int / float /
        bool / str / array / struct / any — or "" for anything the
        kind-level check does not cover. Type names (bare or one-dot
        qualified) pass through unresolved for the whole-program pass."""
        kind, _ = self._parse_type_kind()
        self._ann_spec = [self._spec_member]
        if self._current().type == TokenType.PIPE:
            members = [kind]
            while self._match(TokenType.PIPE):
                mk, _ = self._parse_type_kind()
                members.append(mk)
                self._ann_spec.append(self._spec_member)
            return "union_none" if "none" in members else "union"
        if kind in ("int", "float", "bool", "str", "array", "struct", "any", "fn"):
            return kind
        if kind == "none":
            return ""
        return kind

    def _assignment(self) -> Assignment:
        ident_tok = self._eat_name("variable")
        self._eat(TokenType.ARROW)
        expr = self._expression()
        self._eat(TokenType.SEMI)
        return Assignment(ident_tok.value, expr, is_decl=False, line=ident_tok.line, col=ident_tok.col)

    def _type_without_var(self) -> Assignment:
        """`x: T <- e;` is refused: a type is written where a variable is
        declared. The statement is parsed to its end, so that it records one
        error."""
        ident_tok = self._eat_name("variable")
        name = ident_tok.value
        self._record_error(
            f"cannot give a type to '{name}' without 'var' "
            f"(to declare: var {name}: ... <- ...; to assign: {name} <- ...)",
            ident_tok.line, ident_tok.col)
        self._eat(TokenType.COLON)
        self._type_ann_kind()
        self._eat(TokenType.ARROW)
        expr = self._expression()
        self._eat(TokenType.SEMI)
        return Assignment(name, expr, is_decl=False, line=ident_tok.line, col=ident_tok.col)

    def _var_decl(self) -> Assignment:
        var_tok = self._eat(TokenType.VAR)
        ident_tok = self._eat_name("variable")
        name = ident_tok.value
        # Optional type annotation: var x: int <- expr; the kind head is
        # retained for the runtime kind check at this declaration edge.
        tkind = ""
        tsig = None
        tspec = None
        if self._current().type == TokenType.COLON:
            self._eat(TokenType.COLON)
            tkind = self._type_ann_kind()
            tspec = self._ann_spec
            if tkind == "fn":
                tsig = self._last_fn_sig
        self._eat(TokenType.ARROW)
        expr = self._expression()
        self._eat(TokenType.SEMI)
        # Track at the `var` keyword position so error messages point there.
        return Assignment(name, expr, is_decl=True, line=var_tok.line, col=var_tok.col,
                          type_kind=tkind, type_sig=tsig, type_spec=tspec)

    def _print_stmt(self) -> PrintStmt:
        self._eat(TokenType.PRINT)
        self._eat(TokenType.LPAREN)
        expr = self._expression()
        self._eat(TokenType.RPAREN)
        self._eat(TokenType.SEMI)
        return PrintStmt(expr)

    def _import_stmt(self) -> ImportStmt:
        self._eat(TokenType.IMPORT)
        tok = self._current()
        if tok.type != TokenType.STRING:
            raise ParseError(f"import expects a string path at line {tok.line}, col {tok.col}, got {tok.type.name}")
        path = tok.value
        self._eat(TokenType.STRING)
        # Default namespace = basename of path, strip optional .arrow.
        base = path
        if base.endswith(".arrow"):
            base = base[:-len(".arrow")]
        for sep in ("/", "\\"):
            if sep in base:
                base = base.rsplit(sep, 1)[1]
        # Optional `as <ident>` override. `as` is not a reserved keyword;
        # we recognize it by peeking at the next IDENT token's value so it
        # remains usable as a regular variable name elsewhere.
        nxt = self._current()
        if nxt.type == TokenType.IDENT and nxt.value == "as":
            self._eat(TokenType.IDENT)
            alias_tok = self._current()
            if alias_tok.type != TokenType.IDENT:
                raise ParseError(f"`as` expects an identifier at line {alias_tok.line}, col {alias_tok.col}, got {alias_tok.type.name}")
            base = alias_tok.value
            self._eat(TokenType.IDENT)
        items = []
        if self._current().type == TokenType.LBRACE:
            self._eat(TokenType.LBRACE)
            items.append(self._import_item())
            while self._match(TokenType.COMMA):
                if self._current().type == TokenType.RBRACE:
                    break  # trailing comma
                items.append(self._import_item())
            self._eat(TokenType.RBRACE)
        self._eat(TokenType.SEMI)
        return ImportStmt(path=path, name=base, items=items,
                          line=tok.line, col=tok.col)

    def _import_item(self) -> tuple:
        """One `name` or `name as bound` entry of an import list."""
        itok = self._current()
        if itok.type != TokenType.IDENT:
            raise ParseError(f"import list expects an identifier at line {itok.line}, col {itok.col}, got {itok.type.name}")
        orig = self._eat(TokenType.IDENT).value
        bound = orig
        nxt = self._current()
        if nxt.type == TokenType.IDENT and nxt.value == "as":
            self._eat(TokenType.IDENT)
            btok = self._current()
            if btok.type != TokenType.IDENT:
                raise ParseError(f"`as` expects an identifier at line {btok.line}, col {btok.col}, got {btok.type.name}")
            bound = self._eat(TokenType.IDENT).value
        return (orig, bound)

    def _return_stmt(self) -> ReturnStmt:
        self._eat(TokenType.RETURN)
        if self._current().type == TokenType.SEMI:
            self._eat(TokenType.SEMI)
            return ReturnStmt(None)
        expr = self._expression()
        self._eat(TokenType.SEMI)
        return ReturnStmt(expr)

    def _fn_decl(self) -> FnDecl:
        ftok = self._current()
        self._eat(TokenType.FN)
        name = self._eat_name("function").value
        tparams = self._type_params()
        self._tparams = tparams + self._tparams
        for tp in tparams:
            self.type_uses.append(TypeUse("<param>" + tp, [], ftok.line, ftok.col))
        params, pkinds, psigs = self._param_list()
        pspecs = self._param_specs
        # Optional return type annotation — kind head retained for the return check.
        rkind = ""
        rsig = None
        rspec = None
        if self._current().type == TokenType.COLON:
            self._eat(TokenType.COLON)
            rkind = self._type_ann_kind()
            rspec = self._ann_spec
            if rkind == "fn":
                rsig = self._last_fn_sig
        body = self._block()
        self._tparams = self._tparams[len(tparams):]
        return FnDecl(name, params, body.statements,
                      param_kinds=pkinds, ret_kind=rkind, tparams=tparams,
                      param_sigs=psigs, ret_sig=rsig,
                      param_specs=pspecs, ret_spec=rspec)

    def _param_list(self) -> tuple[list[str], list[str], list]:
        self._eat(TokenType.LPAREN)
        params = []
        kinds = []
        sigs = []
        specs = []

        def param():
            params.append(self._eat_name("parameter").value)
            # Optional per-param type annotation: fn f(x: type, y: type) —
            # the kind head is retained for the param-bind checks, the
            # signature of a fn type for adoption at calls.
            if self._current().type == TokenType.COLON:
                self._eat(TokenType.COLON)
                kinds.append(self._type_ann_kind())
                specs.append(self._ann_spec)
                sigs.append(self._last_fn_sig if kinds[-1] == "fn" else None)
            else:
                kinds.append("")
                specs.append(None)
                sigs.append(None)

        if self._current().type != TokenType.RPAREN:
            param()
            while self._match(TokenType.COMMA):
                param()
        self._eat(TokenType.RPAREN)
        self._param_specs = specs
        return params, kinds, sigs

    def _type_decl(self) -> TypeDecl:
        """type Name <- Type; declare a structural alias. Runtime-typed, so
        only (kind, pfields) is needed, for match-arm dispatch; names on the
        right-hand side stay unresolved until the whole-program pass."""
        tok = self._current()
        self._eat(TokenType.IDENT)            # 'type'
        name = self._declared_type_name("type")
        tparams = self._type_params()
        self._eat(TokenType.ARROW)
        outer_uses, self.type_uses = self.type_uses, []
        self._tparams = tparams + self._tparams
        kind, pfields = self._parse_type_kind()
        spec = [self._spec_member]
        sig = self._last_fn_sig if kind == "fn" else None
        if self._current().type == TokenType.PIPE:
            while self._match(TokenType.PIPE):
                self._parse_type_kind()
                spec.append(self._spec_member)
            kind, pfields = "union", None
            sig = None
        self._eat(TokenType.SEMI)
        self._tparams = self._tparams[len(tparams):]
        uses, self.type_uses = self.type_uses, outer_uses
        return TypeDecl(name=name, rhs_kind=kind, rhs_pfields=pfields,
                        line=tok.line, col=tok.col, tparams=tparams,
                        type_uses=uses, rhs_sig=sig, rhs_spec=spec)

    def _type_params(self) -> list:
        """`<A, B>` after a declared name; [] when absent."""
        params = []
        if self._current().type == TokenType.LT:
            self._eat(TokenType.LT)
            params.append(self._declared_type_name("type parameter"))
            while self._match(TokenType.COMMA):
                params.append(self._declared_type_name("type parameter"))
            self._eat(TokenType.GT)
        return params

    def _declared_type_name(self, role: str) -> str:
        """The name of a type or of a type parameter being declared."""
        tok = self._eat_name(role)
        if tok.value == "ptr":
            self._record_error("'ptr' is the pointer type and cannot be declared",
                               tok.line, tok.col)
        return tok.value

    def _type_args(self, name: str, line: int, col: int):
        """`<T1, T2>` after a type name in a type position; records the use."""
        args = []
        specs = []
        if self._current().type == TokenType.LT:
            self._eat(TokenType.LT)
            args.append(self._type_arg())
            specs.append(self._arg_spec)
            while self._match(TokenType.COMMA):
                args.append(self._type_arg())
                specs.append(self._arg_spec)
            self._eat(TokenType.GT)
        if args or name == "ptr" or name not in _RESERVED_KINDS:
            self.type_uses.append(TypeUse(name, args, line, col))
        self._arg_specs = specs

    def _type_arg(self):
        """One type argument: a name (with its own arguments) or a
        composite; composites are consumed and contribute no name."""
        tok = self._current()
        kind, _ = self._parse_type_kind()
        spec = [self._spec_member]
        while self._match(TokenType.PIPE):
            self._parse_type_kind()
            spec.append(self._spec_member)
        self._arg_spec = spec
        return kind

    def _type_spec(self):
        """Parse a type annotation (what _skip_type_ann accepts) and return
        its spec: the list of its members as written, more than one for a
        union. A member is a kind name ("int", "float", "bool", "str",
        "none", "array", "struct", "fn", "any"), ("struct", [(field,
        spec), ...]) for a struct type with its fields, ("param", name)
        for a type parameter in scope, ("use", name, [spec, ...]) for a
        type name with its arguments, ("ptr", spec) for a pointer type
        with the type it points to, or ("group", spec) for a type in
        parentheses."""
        self._parse_type_kind()
        spec = [self._spec_member]
        while self._match(TokenType.PIPE):
            self._parse_type_kind()
            spec.append(self._spec_member)
        return spec

    def _parse_type_kind(self):
        """Parse a single (non-union) type for a match arm; return
        (kind, pfields). pfields is the list of field names for a struct
        pattern (used for structural arm dispatch), else None. The type
        as written is left in self._spec_member."""
        t = self._current().type
        if t == TokenType.LPAREN:
            self._eat(TokenType.LPAREN)
            ptypes = []
            if self._current().type != TokenType.RPAREN:
                ptypes.append(self._type_ann_type())
                while self._match(TokenType.COMMA):
                    ptypes.append(self._type_ann_type())
            self._eat(TokenType.RPAREN)
            if len(ptypes) == 1 and self._current().type != TokenType.FAT_ARROW:
                self._spec_member = ("group", self._ann_spec)
                return _kind_head(ptypes[0]), None
            self._eat(TokenType.FAT_ARROW)
            rtype = self._type_ann_type()
            self._last_fn_sig = (ptypes, rtype)
            self._spec_member = "fn"
            return "fn", None
        if t == TokenType.LBRACKET:
            self._eat(TokenType.LBRACKET)
            self._skip_type_ann()
            self._eat(TokenType.RBRACKET)
            self._spec_member = "array"
            return "array", None
        if t == TokenType.LBRACE:
            self._eat(TokenType.LBRACE)
            fnames = []
            fspecs = []
            if self._current().type != TokenType.RBRACE:
                fnames.append(self._eat_name("field").value); self._eat(TokenType.COLON); fspecs.append(self._type_spec())
                while self._match(TokenType.COMMA):
                    if self._current().type == TokenType.RBRACE: break
                    fnames.append(self._eat_name("field").value); self._eat(TokenType.COLON); fspecs.append(self._type_spec())
            self._eat(TokenType.RBRACE)
            self._spec_member = ("struct", list(zip(fnames, fspecs)))
            return "struct", fnames
        if t == TokenType.NONE:
            self.pos += 1
            self._spec_member = "none"
            return "none", None
        ntok = self._current()
        name = self._eat_name("type").value
        if self._current().type == TokenType.DOT:
            self._eat(TokenType.DOT)
            name = name + "." + self._eat_name("type").value
        self._type_args(name, ntok.line, ntok.col)
        if name == "ptr":
            target = self._arg_specs[0] if len(self._arg_specs) == 1 else None
            self._spec_member = ("ptr", target)
            return "ptr", None
        if name in self._tparams:
            self._spec_member = ("param", name)
            return "any", None
        if name in _CONCRETE_KINDS:
            self._spec_member = name
        else:
            self._spec_member = ("use", name, self._arg_specs)
        return name, None

    def _parse_arm_pattern(self):
        """Parse one arm pattern (shared by statement and expression match).
        Returns (ptype_kind, name, lit_kind, lit_val, pfields, pspec); does not consume `=>`."""
        name = None
        lit_kind = None
        lit_val = None
        pfields = None
        pspec = None
        cur = self._current()
        nxt_tok = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else None
        nxt = nxt_tok.type if nxt_tok else None
        if cur.type == TokenType.IDENT and cur.value == "_" and nxt == TokenType.FAT_ARROW:
            self._eat(TokenType.IDENT)  # consume the _
            ptype_kind = "_"
        elif cur.type == TokenType.NUMBER and isinstance(cur.value, int) and not isinstance(cur.value, bool):
            ptype_kind = "int"; lit_kind = "int"
            lit_val = self._eat(TokenType.NUMBER).value
        elif cur.type == TokenType.STRING:
            ptype_kind = "str"; lit_kind = "str"
            lit_val = self._eat(TokenType.STRING).value
        elif cur.type == TokenType.BOOL:
            ptype_kind = "bool"; lit_kind = "bool"
            lit_val = self._eat(TokenType.BOOL).value
        elif cur.type == TokenType.MINUS and nxt == TokenType.NUMBER and isinstance(nxt_tok.value, int) and not isinstance(nxt_tok.value, bool):
            self._eat(TokenType.MINUS)
            ptype_kind = "int"; lit_kind = "int"
            lit_val = -self._eat(TokenType.NUMBER).value
        else:
            if cur.type == TokenType.IDENT and nxt == TokenType.COLON:
                name = self._eat(TokenType.IDENT).value
                self._eat(TokenType.COLON)
            ptype_kind, pfields = self._parse_type_kind()
            pspec = self._spec_member
        return ptype_kind, name, lit_kind, lit_val, pfields, pspec

    def _match_stmt(self) -> MatchStmt:
        self._eat(TokenType.MATCH)
        self._eat(TokenType.LPAREN)
        scrutinee = self._expression()
        self._eat(TokenType.RPAREN)
        self._eat(TokenType.LBRACE)
        arms = []
        while self._current().type != TokenType.RBRACE:
            ptype_kind, name, lit_kind, lit_val, pfields, pspec = self._parse_arm_pattern()
            self._eat(TokenType.FAT_ARROW)
            body = self._block()
            arms.append(MatchArm(ptype_kind, name, body.statements, lit_kind, lit_val, pfields, pspec))
            self._match(TokenType.COMMA)
        self._eat(TokenType.RBRACE)
        return MatchStmt(scrutinee, arms)

    def _match_expr(self) -> MatchExpr:
        self._eat(TokenType.MATCH)
        self._eat(TokenType.LPAREN)
        scrutinee = self._expression()
        self._eat(TokenType.RPAREN)
        self._eat(TokenType.LBRACE)
        arms = []
        while self._current().type != TokenType.RBRACE:
            ptype_kind, name, lit_kind, lit_val, pfields, pspec = self._parse_arm_pattern()
            self._eat(TokenType.FAT_ARROW)
            value = self._expression()
            arms.append(MatchExprArm(ptype_kind, name, value, lit_kind, lit_val, pfields, pspec))
            if self._current().type != TokenType.RBRACE:
                self._eat(TokenType.COMMA)
        self._eat(TokenType.RBRACE)
        return MatchExpr(scrutinee, arms)

    def _if_stmt(self) -> IfStmt:
        self._eat(TokenType.IF)
        self._eat(TokenType.LPAREN)
        cond = self._expression()
        self._eat(TokenType.RPAREN)
        then_body = self._block()
        else_body = None
        if self._match(TokenType.ELSE):
            if self._current().type == TokenType.IF:
                else_body = Block([self._if_stmt()])
            else:
                else_body = self._block()
        return IfStmt(cond, then_body.statements, else_body.statements if else_body else None)

    def _while_stmt(self) -> WhileStmt:
        self._eat(TokenType.WHILE)
        self._eat(TokenType.LPAREN)
        cond = self._expression()
        self._eat(TokenType.RPAREN)
        body = self._block()
        return WhileStmt(cond, body.statements)

    def _for_in_stmt(self) -> ForInStmt:
        """Parse: for (x in expr) { body }"""
        self._eat(TokenType.FOR)
        self._eat(TokenType.LPAREN)
        var_name = self._eat_name("loop variable").value
        self._eat(TokenType.IN)
        iterable = self._expression()
        self._eat(TokenType.RPAREN)
        body = self._block()
        return ForInStmt(var_name, iterable, body.statements)

    # ── Expressions ──────────────────────────

    def _expression(self):
        if self._is_arrow_fn():
            return self._arrow_fn()
        return self._or_expr()

    def _is_arrow_fn(self) -> bool:
        if self._current().type != TokenType.LPAREN:
            return False
        depth = 0
        i = self.pos
        while i < len(self.tokens):
            tt = self.tokens[i].type
            if tt == TokenType.LPAREN: depth += 1
            elif tt == TokenType.RPAREN:
                depth -= 1
                if depth == 0:
                    j = i + 1
                    # Skip optional return-type annotation: ): TYPE =>
                    if j < len(self.tokens) and self.tokens[j].type == TokenType.COLON:
                        j += 1
                        # Skip until we hit => or a block/statement terminator.
                        while (j < len(self.tokens)
                               and self.tokens[j].type not in (TokenType.FAT_ARROW,
                                                                TokenType.LBRACE,
                                                                TokenType.SEMI)):
                            j += 1
                    return (j < len(self.tokens)
                            and self.tokens[j].type == TokenType.FAT_ARROW)
            i += 1
        return False

    def _arrow_fn(self) -> ArrowFn:
        params, pkinds, psigs = self._param_list()
        pspecs = self._param_specs
        # Optional return type annotation — kind head retained for the return check.
        rkind = ""
        rsig = None
        rspec = None
        if self._current().type == TokenType.COLON:
            self._eat(TokenType.COLON)
            rkind = self._type_ann_kind()
            rspec = self._ann_spec
            if rkind == "fn":
                rsig = self._last_fn_sig
        self._eat(TokenType.FAT_ARROW)
        if self._current().type == TokenType.LBRACE and not self._is_struct_literal():
            body = self._block()
            return ArrowFn(params, body.statements,
                           param_kinds=pkinds, ret_kind=rkind,
                           param_sigs=psigs, ret_sig=rsig,
                           param_specs=pspecs, ret_spec=rspec)
        else:
            expr = self._expression()
            return ArrowFn(params, expr,
                           param_kinds=pkinds, ret_kind=rkind,
                           param_sigs=psigs, ret_sig=rsig,
                           param_specs=pspecs, ret_spec=rspec)

    def _or_expr(self):
        left = self._and_expr()
        while self._match(TokenType.OR):
            left = BinOp('||', left, self._and_expr())
        return left

    def _and_expr(self):
        left = self._equality()
        while self._match(TokenType.AND):
            left = BinOp('&&', left, self._equality())
        return left

    def _equality(self):
        left = self._comparison()
        while tok := self._match(TokenType.EQ, TokenType.NEQ):
            left = BinOp(tok.value, left, self._comparison())
        return left

    def _comparison(self):
        left = self._addition()
        while tok := self._match(TokenType.LT, TokenType.GT, TokenType.LTE, TokenType.GTE):
            left = BinOp(tok.value, left, self._addition())
        return left

    def _addition(self):
        left = self._multiplication()
        while tok := self._match(TokenType.PLUS, TokenType.MINUS):
            left = BinOp(tok.value, left, self._multiplication())
        return left

    def _multiplication(self):
        left = self._unary()
        while tok := self._match(TokenType.STAR, TokenType.SLASH, TokenType.PERCENT):
            left = BinOp(tok.value, left, self._unary())
        return left

    def _unary(self):
        if self._match(TokenType.MINUS):
            return UnaryOp('-', self._unary())
        if self._match(TokenType.NOT):
            return UnaryOp('!', self._unary())
        if self._match(TokenType.STAR):
            return UnaryOp('*', self._unary())
        if amp := self._match(TokenType.AMP):
            return self._address_of(amp)
        return self._postfix()

    def _address_of(self, amp):
        """`&x`: only a variable has an address, so a name follows the `&`
        and no element, field or call follows the name. The operand is parsed
        all the same, so that the statement records one error."""
        name = self._current()
        if name.type != TokenType.IDENT or self._peek_type(1) in (
                TokenType.LBRACKET, TokenType.DOT, TokenType.LPAREN):
            self._record_error("'&' takes the name of a variable", amp.line, amp.col)
            return UnaryOp('&', self._unary(), amp.line, amp.col)
        self.pos += 1
        return UnaryOp('&', Identifier(name.value), amp.line, amp.col)

    def _postfix(self):
        """Parse postfix: calls f(args), indexing expr[i], dot access expr.field."""
        expr = self._primary()
        while True:
            if self._current().type == TokenType.LPAREN:
                self._eat(TokenType.LPAREN)
                args = []
                if self._current().type != TokenType.RPAREN:
                    args.append(self._expression())
                    while self._match(TokenType.COMMA):
                        args.append(self._expression())
                self._eat(TokenType.RPAREN)
                expr = CallExpr(expr, args)
            elif self._current().type == TokenType.LBRACKET:
                self._eat(TokenType.LBRACKET)
                index = self._expression()
                self._eat(TokenType.RBRACKET)
                expr = IndexExpr(expr, index)
            elif self._current().type == TokenType.DOT:
                self._eat(TokenType.DOT)
                field = self._eat_name("field").value
                expr = DotExpr(expr, field)
            else:
                break
        return expr

    def _primary(self):
        tok = self._current()

        if tok.type == TokenType.MATCH:
            return self._match_expr()
        if tok.type == TokenType.NUMBER:
            self.pos += 1
            return NumberLit(tok.value)
        if tok.type == TokenType.STRING:
            self.pos += 1
            return StringLit(tok.value)
        if tok.type == TokenType.BOOL:
            self.pos += 1
            return BoolLit(tok.value)
        if tok.type == TokenType.NONE:
            self.pos += 1
            return NoneLit()
        if tok.type == TokenType.IDENT:
            self.pos += 1
            return Identifier(tok.value)

        if tok.type == TokenType.LBRACKET:
            return self._array_literal()

        if tok.type == TokenType.LBRACE:
            if self._is_struct_literal():
                return self._struct_literal()
            # Otherwise it's a block — but blocks aren't expressions in Arrow Lang,
            # so this would be a parse error in expression context
            raise ParseError(f"Unexpected '{{' in expression at line {tok.line}, col {tok.col}")

        if tok.type == TokenType.LPAREN:
            self._eat(TokenType.LPAREN)
            expr = self._expression()
            self._eat(TokenType.RPAREN)
            return expr

        word = _keyword_word(tok)
        if word is not None:
            self._record_error(
                f"'{word}' is a keyword and cannot be used as a value",
                tok.line, tok.col)
            self.pos += 1
            return NumberLit(0)
        raise ParseError(
            f"Unexpected token {tok.type.name} ({tok.value!r}) "
            f"at line {tok.line}, col {tok.col}")

    def _array_literal(self) -> ArrayLit:
        self._eat(TokenType.LBRACKET)
        elements = []
        if self._current().type != TokenType.RBRACKET:
            elements.append(self._expression())
            while self._match(TokenType.COMMA):
                elements.append(self._expression())
        self._eat(TokenType.RBRACKET)
        return ArrayLit(elements)

    def _struct_literal(self) -> StructLit:
        """Parse: { key: expr, key: expr, ... }"""
        self._eat(TokenType.LBRACE)
        fields = []
        if self._current().type != TokenType.RBRACE:
            # Keys can be IDENT or STRING
            if self._current().type == TokenType.STRING:
                key = self._eat(TokenType.STRING).value
            else:
                key = self._eat_name("field").value
            self._eat(TokenType.COLON)
            val = self._expression()
            fields.append((key, val))
            while self._match(TokenType.COMMA):
                if self._current().type == TokenType.RBRACE:
                    break  # trailing comma
                if self._current().type == TokenType.STRING:
                    key = self._eat(TokenType.STRING).value
                else:
                    key = self._eat_name("field").value
                self._eat(TokenType.COLON)
                val = self._expression()
                fields.append((key, val))
        self._eat(TokenType.RBRACE)
        return StructLit(fields)


# ─────────────────────────────────────────────
#  INTERPRETER
# ─────────────────────────────────────────────
class ReturnSignal(Exception):
    def __init__(self, value: Any, literal: bool = False):
        self.value = value
        self.literal = literal   # the returned expression was an arrow fn literal


class RuntimeError_(Exception):
    pass


# Top-level names of imported modules as _rename_module mangles them,
# with the name written in the module; messages show the written one.
_WRITTEN_NAMES = {}


def _mangle_top_name(mod_name: str, name: str) -> str:
    mangled = f"__mod_{mod_name}__{name}"
    _WRITTEN_NAMES[mangled] = name
    return mangled


def _user_name(name: str) -> str:
    return _WRITTEN_NAMES.get(name, name)


def _value_kind(v) -> str:
    """Map a runtime value to its universal kind name (native tag order;
    bool tested before int because Python bool subclasses int). Values
    with no mapping are 'opaque' and pass every runtime kind expectation."""
    if v is None: return "none"
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "array"
    if isinstance(v, Struct): return "struct"
    if isinstance(v, Function): return "fn"
    if isinstance(v, Pointer): return "ptr"
    return "opaque"


class Pointer:
    """A pointer made with `&x`: the variable it points to, as the
    environment that holds the variable and its name."""
    __slots__ = ("env", "name")

    def __init__(self, env, name: str):
        self.env = env
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Pointer) and self.env is other.env and self.name == other.name

    def __hash__(self):
        return hash((id(self.env), self.name))


# The kind of a pointer names the kind of the variable it points to:
# "ptr<int>", "ptr<ptr<str>>", "ptr<any>" for a variable of type any,
# "ptr<union>" for a variable of a union type, whichever union it is. A
# variable whose kind the interpreter could not tell where it was declared
# (_classify_kind) has the kind "?", and a bare "ptr" is a pointer whose
# target it could not tell.
def _kind_is_exact(k: str) -> bool:
    while k.startswith("ptr<"):
        k = k[4:-1]
    return k not in ("", "ptr", "?")


def _ptr_kind_fits(want: str, got: str) -> bool:
    """Whether a pointer of kind `got` goes where a pointer type of kind
    `want` is written. A target written any takes every target: the type
    may stand for a type parameter, and a read or a store through such a
    pointer looks at the variable itself. A target written as a union
    takes a variable of a union type."""
    while True:
        if want == "any":
            return True
        if want == "ptr":
            return got.startswith("ptr")
        if not want.startswith("ptr<"):
            return want == got
        if not got.startswith("ptr<"):
            return False
        want, got = want[4:-1], got[4:-1]


def _target_kind(p, seen=()) -> str:
    """The kind of the variable a pointer points to, as its declaration
    fixed it. Where the interpreter does not know that kind it is the kind
    of the value the variable holds now; a variable met again on the way
    holds a pointer that leads back to it, which only an any can."""
    env, name = p.env, p.name
    if env.tests.get(name) is not None:
        return "union"
    k = env.kinds.get(name, "")
    if k in ("union", "union_none"):
        return "union"
    if k == "":
        return "any"
    if _kind_is_exact(k):
        return k
    key = (id(env), name)
    if key in seen:
        raise _TargetLoop(key)
    try:
        return _kind_text(env.vars[name], seen + (key,))
    except _TargetLoop as loop:
        if loop.args[0] != key:
            raise
        return "any"


class _TargetLoop(Exception):
    pass


def _kind_text(v, seen=()) -> str:
    """The kind of a value; for a pointer, with the kind of its target."""
    if isinstance(v, Pointer):
        return f"ptr<{_target_kind(v, seen)}>"
    return _value_kind(v)


def _field_kinds_fit(kinds, fields) -> bool:
    """Does every field value have a kind its field's type allows?
    kinds: field -> set of kinds, None when any kind fits."""
    if not kinds:
        return True
    for fname, allowed in kinds.items():
        if allowed is None:
            continue
        k = _value_kind(fields[fname])
        if k != "opaque" and k not in allowed:
            return False
    return True


def _any_check(val, want: str):
    """Runtime kind check at an annotated edge. An unannotated, any or
    union expectation emits no check; opaque values pass everything;
    every other kind must be the expected one (int, float and bool do
    not stand in for each other). The message matches the native one
    byte-for-byte once main() prefixes 'Error: '."""
    if want == "" or want == "any" or want == "union" or want == "union_none" or want == "?":
        return
    got = _value_kind(val)
    if got == "opaque" or got == want:
        return
    if want.startswith("ptr<") and got == "ptr":
        got = _kind_text(val)
        if _ptr_kind_fits(want, got):
            return
        raise RuntimeError_(f"expected {want} in any, got {got}")
    if want.startswith("ptr"):
        want = "ptr"
    raise RuntimeError_(f"expected {want} in any, got {got}")


_KIND_ORDER = ("int", "float", "bool", "str", "array", "struct", "fn", "none", "ptr")


def _union_check(val, tests):
    """Runtime check where a union is expected: the value must be one of
    the members, told by looking at it — its kind, and for a struct its
    field names and the kinds of its field values. tests comes from
    _TypeView.union_tests; None means any value fits. The messages match
    the native ones byte-for-byte once main() prefixes 'Error: '."""
    if tests is None:
        return
    got = _value_kind(val)
    if got == "opaque":
        return
    kinds = set()
    for kind, pfields, pfield_kinds in tests:
        if kind.startswith("ptr"):
            kinds.add("ptr")
            if got == "ptr" and _ptr_kind_fits(kind, _kind_text(val)):
                return
            continue
        kinds.add(kind)
        if kind != got:
            continue
        if pfields is None:
            return
        if set(pfields) == set(val.fields().keys()) \
                and _field_kinds_fit(pfield_kinds, val.fields()):
            return
    if got in kinds:
        raise RuntimeError_(f"{got} fits no member of the union")
    want = " or ".join(k for k in _KIND_ORDER if k in kinds)
    raise RuntimeError_(f"expected {want} in any, got {got}")


def _arity_str(lo: int, hi: int) -> str:
    if lo == hi:
        return "1 argument" if lo == 1 else f"{lo} arguments"
    return f"{lo} or {hi} arguments"


def _builtin_check(val, want: str):
    """'indexable' accepts str or array and reports 'array' on mismatch."""
    got = _value_kind(val)
    if got == "opaque" or got == want:
        return
    if want == "indexable":
        if got in ("str", "array"):
            return
        want = "array"
    raise RuntimeError_(f"expected {want} in any, got {got}")


_BUILTIN_RET_KINDS = {
    "len": "int", "push": "int", "pop": "any", "keys": "array",
    "read_file": "union_none", "write_file": "bool", "append_file": "bool",
    "input": "str", "exec_cmd": "int", "args": "any",
    "char_code": "int", "from_char_code": "str", "substring": "str",
    "char_at": "str", "str_len": "int", "file_exists": "bool",
    "exit": "none", "int": "int", "float": "float",
}


def _float_to_int(v: float) -> int:
    """int(x): the fraction is dropped; NaN gives 0 and a value outside the
    int range gives the nearest end of it, as natively."""
    if v != v:
        return 0
    if v >= 9223372036854775808.0:
        return 9223372036854775807
    if v <= -9223372036854775808.0:
        return -9223372036854775808
    return int(v)


def _fn_is_unit(fn) -> bool:
    """True when no path returns a value. Cached."""
    c = getattr(fn, "_unit_cached", None)
    if c is not None:
        return c
    if not isinstance(fn.body, list):      # expression-bodied arrow fn
        fn._unit_cached = False
        return False
    found = [False]
    def walk(n):
        if found[0] or n is None or isinstance(n, (str, int, float, bool)):
            return
        if isinstance(n, list):
            for x in n:
                walk(x)
            return
        if isinstance(n, ReturnStmt):
            if n.expr is not None and n.expr is not False:
                found[0] = True
            return
        if isinstance(n, (FnDecl, ArrowFn)):
            return
        for v in getattr(n, "__dict__", {}).values():
            walk(v)
    walk(fn.body)
    fn._unit_cached = not found[0]
    return fn._unit_cached


def _classify_static(node, env) -> str:
    """Returns a kind head, "any" when
    unknown, or "unit" for calls of functions that return no value."""
    k = _classify_kind(node, env)
    return "any" if k == "?" else k


def _classify_kind(node, env) -> str:
    """_classify_static, with "?" where the interpreter cannot tell the
    kind that the compiler's checker would give: an element, a field, a
    loop variable. "any" is then the type any itself."""
    if isinstance(node, NumberLit):
        return "float" if isinstance(node.value, float) else "int"
    if isinstance(node, StringLit):
        return "str"
    if isinstance(node, BoolLit):
        return "bool"
    if isinstance(node, ArrayLit):
        return "array"
    if isinstance(node, StructLit):
        return "struct"
    if isinstance(node, ArrowFn):
        return "fn"
    if isinstance(node, Identifier):
        e = env
        while e is not None:
            if node.name in e.vars:
                if node.name in e.fn_names:
                    return "fn"
                k = e.kinds.get(node.name, "any")
                if k == "":
                    return "any"
                return k if _kind_is_exact(k) else "?"
            e = e.parent
        return "?"
    if isinstance(node, UnaryOp):
        if node.op == "!":
            return "bool"
        if node.op == "&":
            return _address_kind(node.operand, env)
        if node.op == "*":
            k = _classify_kind(node.operand, env)
            if k.startswith("ptr<"):
                return k[4:-1]
            return "any" if k == "any" else "?"
        return _classify_kind(node.operand, env)
    if isinstance(node, BinOp):
        if node.op in ("=", "==", "!=", "<", ">", "<=", ">=", "&&", "||"):
            return "bool"
        lk = _classify_kind(node.left, env)
        rk = _classify_kind(node.right, env)
        if node.op == "+" and "str" in (lk, rk):
            return "str"
        if node.op in ("+", "-", "*", "/", "%"):
            if "float" in (lk, rk):
                return "float"
            if lk == "int" and rk == "int":
                return "int"
        return "?"
    if isinstance(node, CallExpr) and isinstance(node.callee, Identifier):
        n = node.callee.name
        if n in _BUILTIN_RET_KINDS:
            return _BUILTIN_RET_KINDS[n]
        e, fnv = env, None
        while e is not None:
            if n in e.vars:
                fnv = e.vars[n]
                break
            e = e.parent
        if isinstance(fnv, Function):
            if fnv.ret_kind != "":
                return fnv.ret_kind
            return "unit" if _fn_is_unit(fnv) else "any"
        return "?"
    return "?"


def _address_kind(operand, env) -> str:
    """The kind of `&x`: "ptr<kind of x>", a bare "ptr" when the kind of
    x is not known here."""
    if isinstance(operand, Identifier):
        name = operand.name
        e = env
        while e is not None:
            if name in e.vars:
                if e.tests.get(name) is not None:
                    return "ptr<union>"
                k = e.kinds.get(name, "")
                if k in ("union", "union_none"):
                    return "ptr<union>"
                if k == "":
                    return "ptr<any>"
                return f"ptr<{k}>" if _kind_is_exact(k) else "ptr"
            e = e.parent
    return "ptr"



class Environment:
    # The names that a fn declaration bound here. An environment gets a
    # set of its own with its first such name (note_fn).
    fn_names = frozenset()

    def __init__(self, parent: 'Environment | None' = None, is_fn_root: bool = False):
        self.vars: dict[str, Any] = {}
        # Annotation kind heads for bindings declared with a type.
        # Reassignments through assign() re-check against the owning
        # scope's recorded kind, mirroring the native declared-slot rule.
        self.kinds: dict[str, str] = {}
        self.tests: dict[str, Any] = {}
        self.parent = parent
        # Function-boundary marker: assignment walks up looking for an
        # existing binding to mutate, but stops at a function root so it
        # cannot write into a closure's captured scope. Reads (`get`) walk
        # freely across the boundary so closures can still see captured
        # values; assignments create or error instead, preserving Arrow's
        # by-snapshot closure convention.
        self.is_fn_root = is_fn_root

    def get(self, name: str):
        if name in self.vars:
            return self.vars[name]
        if self.parent is not None:
            return self.parent.get(name)
        raise RuntimeError_(f"Undefined variable '{_user_name(name)}'")

    def note_fn(self, name: str):
        if not self.fn_names:
            self.fn_names = set()
        self.fn_names.add(name)

    def owner(self, name: str):
        """The environment that holds the variable, or None."""
        env = self
        while env is not None:
            if name in env.vars:
                return env
            env = env.parent
        return None

    def store(self, name: str, value: Any):
        """Give a variable of this environment a new value. A variable
        declared with a type keeps its kind for life, so the value is
        checked against the kind recorded at the declaration."""
        k = self.kinds.get(name, "")
        if k != "":
            _any_check(value, k)
        if self.tests:
            _union_check(value, self.tests.get(name))
        self.vars[name] = value

    def declare(self, name: str, value: Any, kind: str = "", tests=None):
        # Always create a fresh binding in the *current* scope. Error if a
        # name with the same identifier already exists in this same scope
        # (catches accidental redeclaration). Outer-scope bindings of the
        # same name are shadowed, not errored — that's intentional.
        if name in self.vars:
            raise RuntimeError_(f"redeclaration of '{_user_name(name)}' in the same scope")
        self.vars[name] = value
        if kind != "":
            self.kinds[name] = kind
        if tests is not None:
            self.tests[name] = tests

    def assign(self, name: str, value: Any) -> bool:
        # Walk all the way up to find an existing binding. No function
        # boundary — a closure that writes a bare `name <- ...` to a
        # captured outer-fn local mutates the actual cell, not a snapshot.
        # Globals are the topmost env in the chain, so this also handles
        # function-writes-to-global without a separate fallback.
        env = self
        while env is not None:
            if name in env.vars:
                # A binding declared with an annotation keeps its kind
                # for life — later writes re-check, like the native slot.
                k = env.kinds.get(name, "")
                if k != "":
                    _any_check(value, k)
                if env.tests:
                    _union_check(value, env.tests.get(name))
                env.vars[name] = value
                return True
            env = env.parent
        return False

    def set(self, name: str, value: Any):
        # Legacy auto-declare path kept around for any remaining call sites
        # during the var-keyword migration. New code goes through declare
        # or assign explicitly. Behaviour mirrors the original set(): walk
        # up within the function to find a binding, otherwise drop a fresh
        # one in the current scope.
        if not self.assign(name, value):
            self.vars[name] = value


def _kind_head(t) -> str:
    """The kind head of a type in a signature: a nested signature is fn."""
    return "fn" if isinstance(t, tuple) else t


def _adopt_sig(fnval, sig):
    """An arrow fn literal written where a fn type is expected takes that
    type's parameter and return types for the ones it left unannotated."""
    ptypes, rtype = sig
    if len(ptypes) != len(fnval.params):
        return
    pk = list(fnval.param_kinds) if fnval.param_kinds else [""] * len(fnval.params)
    ps = list(fnval.param_sigs) if fnval.param_sigs else [None] * len(fnval.params)
    for i, pt in enumerate(ptypes):
        if pk[i] in ("", "any"):
            pk[i] = _kind_head(pt)
            ps[i] = pt if isinstance(pt, tuple) else None
    fnval.param_kinds = pk
    fnval.param_sigs = ps
    if fnval.ret_kind == "":
        fnval.ret_kind = _kind_head(rtype)
        fnval.ret_sig = rtype if isinstance(rtype, tuple) else None


class Function:
    def __init__(self, name: str, params: list[str], body: Any, closure: Environment,
                 param_kinds: list | None = None, ret_kind: str = "",
                 param_sigs: list | None = None, ret_sig=None,
                 param_tests: list | None = None, ret_tests=None):
        self.name = name
        self.params = params
        self.body = body
        self.closure = closure
        # Annotation kind heads for the param-bind and return checks, and
        # the signatures of fn-typed positions for adoption at calls.
        self.param_kinds = param_kinds if param_kinds is not None else []
        self.ret_kind = ret_kind
        self.param_sigs = param_sigs if param_sigs is not None else []
        self.ret_sig = ret_sig
        self.param_tests = param_tests if param_tests is not None else []
        self.ret_tests = ret_tests

    def __repr__(self):
        return f"<fn {_user_name(self.name)}({', '.join(self.params)})>"


class Struct:
    """Runtime representation of a struct/record."""
    def __init__(self, fields: dict[str, Any]):
        self._fields = fields

    def get(self, name: str):
        if name not in self._fields:
            raise RuntimeError_(f"Struct has no field '{name}'")
        return self._fields[name]

    def set(self, name: str, value: Any):
        if name not in self._fields:
            raise RuntimeError_(f"Struct has no field '{name}'")
        self._fields[name] = value

    def fields(self):
        return self._fields

    def __repr__(self):
        return "{" + ", ".join(f"{k}: ..." for k in self._fields) + "}"


BUILTINS = {"len", "push", "pop", "keys", "read_file", "write_file", "append_file", "input",
            "char_code", "from_char_code", "substring", "char_at", "str_len",
            "exec_cmd", "args", "file_exists", "exit", "int", "float"}


class Interpreter:
    def __init__(self):
        self.env = Environment()
        # Top-level scope kept separately so an assignment from inside a
        # function body can reach a global binding when there's no
        # matching local on the way up.
        self.globals = self.env
        self.output: list[str] = []

    def run(self, program: Program):
        for stmt in program.statements:
            self._exec(stmt)

    def _exec_block(self, stmts):
        """Run a sequence of statements in a fresh child scope. Bindings
        introduced inside the block die when this returns, which is the
        whole point of block scoping."""
        outer = self.env
        self.env = Environment(parent=outer)
        try:
            for s in stmts: self._exec(s)
        finally:
            self.env = outer

    def _exec(self, node):
        match node:
            case Assignment(name, expr, is_decl, line, col):
                val = self._eval(expr)
                if isinstance(val, Function) and val.name == "<arrow>":
                    val.name = name
                if node.type_sig is not None and isinstance(expr, ArrowFn) and isinstance(val, Function):
                    _adopt_sig(val, node.type_sig)
                if is_decl:
                    # An annotated declaration checks the value's kind
                    # before binding. This runs OUTSIDE the try below — the
                    # trap message carries no position info, matching the
                    # native trap byte-for-byte.
                    if node.type_kind != "":
                        _any_check(val, node.type_kind)
                    if node.type_tests is not None:
                        _union_check(val, node.type_tests)
                    # `var x <- expr;` — fresh binding in current scope.
                    # Redeclaration in the same scope is an error.
                    dk = node.type_kind
                    if dk == "":
                        # Unannotated decls lock to their
                        # classified static kind; unknown ("?") locks
                        # open, as any does.
                        dk = _classify_kind(expr, self.env)
                        if dk == "unit":
                            # A no-value call yields
                            # none; binding it is legal and locks the
                            # name to kind "none".
                            dk = "none"
                    try:
                        self.env.declare(name, val, dk, node.type_tests)
                    except RuntimeError_ as e:
                        # Re-raise with position info for better diagnostics.
                        raise RuntimeError_(f"{e} at line {line}, col {col}")
                else:
                    # `x <- expr;` — reassignment. assign() walks the env
                    # chain freely; that means closures can write to their
                    # captured outer locals (by-reference), and function
                    # bodies can write to globals via the topmost env. The
                    # only failure case is a name that doesn't exist
                    # anywhere — that's the typo case the user wanted
                    # caught. assign() checks the kind recorded at the
                    # declaration, whichever scope owns it.
                    if not self.env.assign(name, val):
                        shown = _user_name(name)
                        raise RuntimeError_(
                            f"cannot reassign undeclared variable '{shown}' "
                            f"at line {line}, col {col} — did you mean `var {shown} <- ...`?"
                        )

            case IndexAssign(obj, index, value):
                target = self._eval(obj)
                idx = self._eval(index)
                val = self._eval(value)
                if not isinstance(target, list):
                    raise RuntimeError_(f"expected array in any, got {_value_kind(target)}")
                if type(idx) is not int:
                    raise RuntimeError_(f"expected int in any, got {_value_kind(idx)}")
                if idx < 0 or idx >= len(target):
                    raise RuntimeError_(f"Index {idx} out of bounds (length {len(target)})")
                target[idx] = val

            case DotAssign(obj, field, value):
                target = self._eval(obj)
                val = self._eval(value)
                if not isinstance(target, Struct):
                    raise RuntimeError_(f"expected struct in any, got {_value_kind(target)}")
                target.set(field, val)

            case DerefAssign(target, value):
                ptr = self._eval(target)
                val = self._eval(value)
                if not isinstance(ptr, Pointer):
                    raise RuntimeError_(f"expected ptr in any, got {_value_kind(ptr)}")
                ptr.env.store(ptr.name, val)

            case PrintStmt(expr):
                val = self._eval(expr)
                text = self._format(val)
                print(text)
                self.output.append(text)

            case MatchStmt(scrutinee, arms):
                # Dynamically typed: a union value is just the underlying
                # value, so dispatch on its runtime type. bool is checked
                # before int (Python bool is an int subclass) — exactly the
                # native tag order. The matching arm runs in a fresh scope
                # with the binding (named, or the scrutinee variable shadowed)
                # bound to the value.
                val = self._eval(scrutinee)
                chosen = self._match_pick(arms, val)
                if chosen is not None:
                    outer = self.env
                    self.env = Environment(parent=outer)
                    try:
                        # A wildcard binds nothing — the scrutinee keeps its
                        # full union value, so no shadow is introduced.
                        if chosen.ptype_kind != "_":
                            bn = chosen.name
                            if bn is None and isinstance(scrutinee, Identifier):
                                bn = scrutinee.name
                            if bn is not None:
                                self.env.declare(bn, val, chosen.ptype_kind)
                                self._bind_match_fields(chosen, val)
                        for s in chosen.body:
                            self._exec(s)
                    finally:
                        self.env = outer

            case IfStmt(cond, then_body, else_body):
                # The condition is evaluated in the enclosing scope. Each
                # branch body is its own block, so declarations inside it
                # die at the closing brace.
                if self._cond(self._eval(cond)):
                    self._exec_block(then_body)
                elif else_body:
                    self._exec_block(else_body)

            case WhileStmt(cond, body):
                # Condition stays in the enclosing scope (it routinely
                # references the loop counter). Each iteration's body is a
                # fresh block — declarations inside die between iterations.
                iterations = 0
                while self._cond(self._eval(cond)):
                    self._exec_block(body)
                    iterations += 1
                    if iterations > 10_000_000:
                        raise RuntimeError_("Infinite loop detected")

            case ForInStmt(var_name, iterable, body):
                # Iterable evaluated in enclosing scope. Each iteration gets
                # a fresh body scope, with the loop variable declared into
                # that scope (so it never accidentally mutates an outer
                # variable with the same name).
                collection = self._eval(iterable)
                if isinstance(collection, list):
                    items = list(collection)
                elif isinstance(collection, str):
                    items = list(collection)
                else:
                    _builtin_check(collection, "indexable")
                    items = []
                outer = self.env
                for item in items:
                    self.env = Environment(parent=outer)
                    self.env.declare(var_name, item, "?")
                    try:
                        for s in body: self._exec(s)
                    finally:
                        self.env = outer

            case Block(stmts):
                self._exec_block(stmts)

            case FnDecl(name, params, body):
                self.env.set(name, Function(name, params, body, self.env,
                                            param_kinds=node.param_kinds,
                                            ret_kind=node.ret_kind,
                                            param_sigs=node.param_sigs,
                                            ret_sig=node.ret_sig,
                                            param_tests=node.param_tests,
                                            ret_tests=node.ret_tests))
                self.env.owner(name).note_fn(name)

            case ReturnStmt(expr):
                raise ReturnSignal(self._eval(expr) if expr is not None else None,
                                   literal=isinstance(expr, ArrowFn))

            case _:
                self._eval(node)

    def _match_pick(self, arms, val):
        """Select the matching arm for `val` (shared by statement and
        expression match), or None. bool is checked before int (Python bool
        subclasses int), matching the native tag order."""
        if val is None: kind = "none"
        elif isinstance(val, bool): kind = "bool"
        elif isinstance(val, int): kind = "int"
        elif isinstance(val, str): kind = "str"
        elif isinstance(val, float): kind = "float"
        elif isinstance(val, list): kind = "array"
        elif isinstance(val, Function): kind = "fn"
        elif isinstance(val, Pointer): kind = "ptr"
        else: kind = "struct"
        for arm in arms:
            if arm.ptype_kind == "_":
                return arm
            if arm.lit_kind is not None:
                if kind == arm.lit_kind and val == arm.lit_val:
                    return arm
                continue
            if arm.ptype_kind.startswith("ptr"):
                if kind == "ptr" and _ptr_kind_fits(arm.ptype_kind, _kind_text(val)):
                    return arm
                continue
            if arm.ptype_kind == kind:
                if kind == "struct":
                    # A struct arm takes a value that has exactly its field
                    # names, each field holding a kind its type allows.
                    if isinstance(val, Struct) and arm.pfields is not None \
                            and set(arm.pfields) == set(val.fields().keys()) \
                            and _field_kinds_fit(arm.pfield_kinds, val.fields()):
                        return arm
                    continue
                return arm
        return None

    def _bind_match_fields(self, chosen, val):
        # Destructuring: a struct-pattern arm binds each of its pattern
        # fields as a local in the arm scope (statement and expression
        # arms alike). The native compiler reaches the same end via a
        # parser desugar (statement arms) and emit-time field binding
        # (expression arms).
        if chosen.ptype_kind == "struct" and chosen.pfields is not None \
                and isinstance(val, Struct):
            fv = val.fields()
            for fname in chosen.pfields:
                self.env.declare(fname, fv[fname], "?")

    def _eval(self, node) -> Any:
        match node:
            case NumberLit(v): return v
            case StringLit(v): return v
            case BoolLit(v): return v
            case NoneLit(): return None
            case Identifier(name): return self.env.get(name)

            case ArrayLit(elements):
                return [self._eval(e) for e in elements]

            case StructLit(fields):
                return Struct({k: self._eval(v) for k, v in fields})

            case IndexExpr(obj, index):
                target = self._eval(obj)
                idx = self._eval(index)
                if isinstance(target, list):
                    if type(idx) is not int:
                        raise RuntimeError_(f"expected int in any, got {_value_kind(idx)}")
                    if idx < 0 or idx >= len(target):
                        raise RuntimeError_(f"Index {idx} out of bounds (length {len(target)})")
                    return target[idx]
                elif isinstance(target, str):
                    if type(idx) is not int:
                        raise RuntimeError_(f"expected int in any, got {_value_kind(idx)}")
                    if idx < 0 or idx >= len(target):
                        raise RuntimeError_(f"Index {idx} out of bounds (length {len(target)})")
                    return target[idx]
                else:
                    raise RuntimeError_(f"expected array in any, got {_value_kind(target)}")

            case DotExpr(obj, field):
                target = self._eval(obj)
                if isinstance(target, Struct):
                    return target.get(field)
                raise RuntimeError_(f"expected struct in any, got {_value_kind(target)}")

            case UnaryOp('-', operand):
                v = self._eval(operand)
                if type(v) is not int and type(v) is not float:
                    raise RuntimeError_(f"expected int in any, got {_value_kind(v)}")
                return -v
            case UnaryOp('!', operand): return not self._cond(self._eval(operand))

            case UnaryOp('&', operand):
                name = operand.name
                env = self.env.owner(name)
                if env is None:
                    raise RuntimeError_(f"Undefined variable '{_user_name(name)}'")
                if name in env.fn_names:
                    raise RuntimeError_(
                        f"cannot take the address of function '{_user_name(name)}'")
                return Pointer(env, name)

            case UnaryOp('*', operand):
                ptr = self._eval(operand)
                if not isinstance(ptr, Pointer):
                    raise RuntimeError_(f"expected ptr in any, got {_value_kind(ptr)}")
                return ptr.env.vars[ptr.name]

            case BinOp(op, left, right):
                return self._eval_binop(op, left, right)

            case ArrowFn(params, body):
                return Function("<arrow>", params, body, self.env,
                                param_kinds=node.param_kinds,
                                ret_kind=node.ret_kind,
                                param_sigs=node.param_sigs,
                                ret_sig=node.ret_sig,
                                param_tests=node.param_tests,
                                ret_tests=node.ret_tests)

            case CallExpr(callee, args):
                return self._eval_call(callee, args)

            case MatchExpr(scrutinee, arms):
                val = self._eval(scrutinee)
                chosen = self._match_pick(arms, val)
                if chosen is None:
                    raise RuntimeError_("match expression had no matching arm")
                outer = self.env
                self.env = Environment(parent=outer)
                try:
                    if chosen.ptype_kind != "_":
                        bn = chosen.name
                        if bn is None and isinstance(scrutinee, Identifier):
                            bn = scrutinee.name
                        if bn is not None:
                            self.env.declare(bn, val, chosen.ptype_kind)
                            self._bind_match_fields(chosen, val)
                    return self._eval(chosen.value)
                finally:
                    self.env = outer

            case _:
                if isinstance(node, TypeDecl):
                    return None

                raise RuntimeError_(f"Cannot evaluate node: {node}")

    def _eval_call(self, callee, args) -> Any:
        if isinstance(callee, Identifier) and callee.name in BUILTINS:
            return self._eval_builtin(callee.name, args)

        fn = self._eval(callee)
        if not isinstance(fn, Function):
            # A non-function callee can only arrive through an any/none
            # flow in checker-accepted programs — same trap as the native
            # declared-any callee check (expected tag 6).
            raise RuntimeError_(f"expected fn in any, got {_value_kind(fn)}")

        # Evaluate and kind-check arguments left-to-right, so a trap
        # on argument i fires before argument i+1 evaluates — matching the
        # native per-argument coercion order at the call site.
        pkinds = fn.param_kinds
        psigs = fn.param_sigs
        ptests = fn.param_tests
        arg_vals = []
        for ai, a in enumerate(args):
            av = self._eval(a)
            if isinstance(a, ArrowFn) and ai < len(psigs) and psigs[ai] is not None:
                _adopt_sig(av, psigs[ai])
            _any_check(av, pkinds[ai] if ai < len(pkinds) else "")
            if ai < len(ptests):
                _union_check(av, ptests[ai])
            arg_vals.append(av)
        if len(arg_vals) != len(fn.params):
            raise RuntimeError_(
                f"call to '{_user_name(fn.name)}': expected {_arity_str(len(fn.params), len(fn.params))} but got {len(arg_vals)}")

        call_env = Environment(parent=fn.closure, is_fn_root=True)
        for pi, (param, val) in enumerate(zip(fn.params, arg_vals)):
            # `declare`, not `set` — the param shouldn't accidentally mutate
            # a same-named binding in the enclosing closure scope. The
            # annotation kind rides along so body reassignments re-check.
            call_env.declare(param, val,
                             pkinds[pi] if pi < len(pkinds) else "",
                             ptests[pi] if pi < len(ptests) else None)

        prev_env = self.env
        self.env = call_env
        result = None
        literal = False
        try:
            if isinstance(fn.body, list):
                for stmt in fn.body: self._exec(stmt)
            else:
                result = self._eval(fn.body)
                literal = isinstance(fn.body, ArrowFn)
        except ReturnSignal as ret:
            result = ret.value
            literal = ret.literal
        finally:
            self.env = prev_env
        if literal and fn.ret_sig is not None and isinstance(result, Function):
            _adopt_sig(result, fn.ret_sig)
        if fn.ret_kind != "":
            # Annotated return edge — same matrix as the native
            # checked unwrap at the return slot. A body that falls off
            # the end yields None, which maps to opaque and passes.
            _any_check(result, fn.ret_kind)
        if fn.ret_tests is not None:
            _union_check(result, fn.ret_tests)
        return result

    def _eval_builtin(self, name: str, args: list) -> Any:
        # Evaluated and checked left-to-right, like user-fn arguments.
        def arg(i, want):
            v = self._eval(args[i])
            _builtin_check(v, want)
            return v

        def arity(lo, hi):
            n = len(args)
            if n < lo or n > hi:
                raise RuntimeError_(f"call to '{name}': expected {_arity_str(lo, hi)} but got {n}")

        if name == "len":
            arity(1, 1)
            return len(arg(0, "indexable"))

        elif name == "push":
            arity(2, 2)
            arr = arg(0, "array")
            val = self._eval(args[1])
            arr.append(val)
            return len(arr)

        elif name == "pop":
            arity(1, 1)
            arr = arg(0, "array")
            if len(arr) == 0:
                raise RuntimeError_("Cannot pop from empty array")
            return arr.pop()

        elif name == "keys":
            arity(1, 1)
            return list(arg(0, "struct").fields().keys())

        elif name == "read_file":
            arity(1, 1)
            path = arg(0, "str")
            # none when the file cannot be read: missing, a directory, no
            # permission.
            try:
                # newline="": no CRLF translation on read — byte-faithful
                # to the native fopen("rb") helper on every platform.
                with open(path, encoding="utf-8", newline="") as f:
                    return f.read()
            except Exception:
                return None

        elif name == "file_exists":
            arity(1, 1)
            path = arg(0, "str")
            # True when read_file would give the text.
            try:
                with open(path, "rb") as f:
                    f.read(1)
                return True
            except OSError:
                return False

        elif name == "write_file":
            arity(2, 2)
            path = arg(0, "str")
            content = arg(1, "str")
            try:
                # newline="": \n stays \n on Windows — matches the
                # native fopen("wb") helper byte-for-byte.
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(content)
                return True
            except Exception:
                return False

        elif name == "append_file":
            arity(2, 2)
            path = arg(0, "str")
            content = arg(1, "str")
            try:
                # newline="": \n stays \n on Windows — matches the
                # native fopen("ab") helper byte-for-byte.
                with open(path, "a", encoding="utf-8", newline="") as f:
                    f.write(content)
                return True
            except Exception:
                return False

        elif name == "input":
            arity(0, 1)
            if len(args) == 1:
                return input(arg(0, "str"))
            return input()

        elif name == "exec_cmd":
            arity(1, 1)
            cmd = arg(0, "str")
            import subprocess
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.stdout:
                print(result.stdout, end='')
            if result.stderr:
                print(result.stderr, end='', file=__import__('sys').stderr)
            return result.returncode

        elif name == "args":
            arity(0, 1)
            import sys
            if len(args) == 0:
                # Return number of script arguments (excluding interpreter and script file)
                # sys.argv = ['lang.py', 'compiler.arrow', arg1, arg2, ...]
                return len(sys.argv) - 2
            idx = arg(0, "int")
            # args(0) = first argument after the script file
            actual_idx = idx + 2  # skip 'lang.py' and the script filename
            if actual_idx < 0 or actual_idx >= len(sys.argv):
                return ""
            return sys.argv[actual_idx]

        elif name == "char_code":
            arity(1, 1)
            val = arg(0, "str")
            if len(val) == 0:
                raise RuntimeError_("char_code() requires a non-empty string")
            return ord(val[0])

        elif name == "from_char_code":
            arity(1, 1)
            return chr(arg(0, "int"))

        elif name == "substring":
            arity(3, 3)
            s = arg(0, "str")
            start = arg(1, "int")
            end = arg(2, "int")
            return s[start:end]

        elif name == "char_at":
            arity(2, 2)
            s = arg(0, "str")
            idx = arg(1, "int")
            if idx < 0 or idx >= len(s):
                raise RuntimeError_(f"Index {idx} out of bounds (length {len(s)})")
            return s[idx]

        elif name == "str_len":
            arity(1, 1)
            return len(arg(0, "str"))

        elif name == "exit":
            arity(1, 1)
            code = arg(0, "int")
            import sys as _sys    # the args branch shadows `sys` locally
            _sys.stdout.flush()
            _sys.exit(int(code) & 0xFF)

        elif name == "int":
            arity(1, 1)
            return _float_to_int(arg(0, "float"))

        elif name == "float":
            arity(1, 1)
            return float(arg(0, "int"))

        raise RuntimeError_(f"Unknown builtin: {name}")

    def _eval_binop(self, op: str, left, right) -> Any:
        # && and || take bools and give a bool; the right side is
        # evaluated only when the left one does not decide.
        if op == '&&':
            if not self._cond(self._eval(left)):
                return False
            return self._cond(self._eval(right))
        if op == '||':
            if self._cond(self._eval(left)):
                return True
            return self._cond(self._eval(right))
        lv = self._eval(left)
        rv = self._eval(right)
        tl = type(lv)
        # Values of different kinds are never equal: no 1 = 1.0, no 1 = true.
        if op == '=':
            return tl is type(rv) and lv == rv
        if op == '!=':
            return tl is not type(rv) or lv != rv
        if op in ('<', '>', '<=', '>='):
            if tl is not type(rv):
                raise self._ordering_mismatch(left, right, lv, rv)
            if tl is Pointer:
                raise RuntimeError_("pointers have no order; only = and != compare them")
            match op:
                case '<':  return lv < rv
                case '>':  return lv > rv
                case '<=': return lv <= rv
                case _:    return lv >= rv
        if op == '+':
            if tl is list and type(rv) is list:
                return lv + rv
            if tl is str or type(rv) is str:
                return self._format(lv) + self._format(rv)
        # Arithmetic takes two ints or two floats ('%' two ints).
        if tl is not type(rv) or (tl is not int and (tl is not float or op == '%')):
            raise self._arith_mismatch(op, left, right, lv, rv)
        match op:
            case '+':  return lv + rv
            case '-':  return lv - rv
            case '*':  return lv * rv
            case '/':
                if rv == 0: raise RuntimeError_("Division by zero")
                if tl is int:
                    # int / int truncates toward zero, exactly at any size.
                    q = abs(lv) // abs(rv)
                    return -q if (lv < 0) != (rv < 0) else q
                return lv / rv
            case '%':
                if rv == 0: raise RuntimeError_("Modulo by zero")
                return lv % rv
            case _: raise RuntimeError_(f"Unknown operator: {op}")

    def _arith_mismatch(self, op, left, right, lv, rv):
        """Natively an operand is checked as the operation's static kind:
        float when the other side is float, int otherwise ('%' is int)."""
        want = "int"
        if op != '%' and "float" in (_classify_static(left, self.env),
                                     _classify_static(right, self.env)):
            want = "float"
        got = _value_kind(lv)
        if got == want:
            got = _value_kind(rv)
        return RuntimeError_(f"expected {want} in any, got {got}")

    def _ordering_mismatch(self, left, right, lv, rv):
        """Natively an any side of < > <= >= is checked as the other side's
        type, and two any sides must be of the same kind."""
        concrete = ("int", "float", "str", "bool")
        sl = _classify_static(left, self.env)
        sr = _classify_static(right, self.env)
        if sr in concrete and sl not in concrete:
            return RuntimeError_(f"expected {sr} in any, got {_value_kind(lv)}")
        if sl in concrete and sr not in concrete:
            return RuntimeError_(f"expected {sl} in any, got {_value_kind(rv)}")
        return RuntimeError_(f"expected {_value_kind(lv)} in any, got {_value_kind(rv)}")

    def _cond(self, val) -> bool:
        """The value of a condition or of an operand of ! && ||."""
        if val is True or val is False:
            return val
        raise RuntimeError_(f"expected bool in any, got {_value_kind(val)}")

    def _format(self, val, in_collection: bool = False) -> str:
        if val is None:
            return "none"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, float):
            # Match Python's repr(float) — always show a decimal point so that
            # 2.0 prints as "2.0", not "2". This also matches the native
            # compiler's float formatter.
            return repr(val)
        if isinstance(val, list):
            return "[" + ", ".join(self._format(v, True) for v in val) + "]"
        if isinstance(val, Struct):
            parts = []
            for k, v in val.fields().items():
                parts.append(f"{k}: {self._format(v, True)}")
            return "{" + ", ".join(parts) + "}"
        if isinstance(val, Function):
            return repr(val)
        if isinstance(val, Pointer):
            return "<ptr>"
        if isinstance(val, str) and in_collection:
            return '"' + val + '"'
        return str(val)


# ─────────────────────────────────────────────
#  MODULE RESOLVER
# ─────────────────────────────────────────────
# Mirrors compiler.arrow's resolver: walks the program, expands every
# `import "x";` into the imported file's top-level declarations with
# names mangled to `__mod_<modname>__<orig>`, and rewrites `mod.sym`
# DotExpr references in the importing file to the mangled identifiers.
def _validate_module(stmts: list, path: str) -> list[str]:
    errors = []
    for s in stmts:
        if not isinstance(s, (FnDecl, Assignment, ImportStmt, TypeDecl)):
            errors.append(f"{path}: module may only contain fn declarations, assignments, type declarations, or imports (got {type(s).__name__})")
    return errors


def _collect_top_names(stmts: list) -> set:
    names = set()
    for s in stmts:
        if isinstance(s, FnDecl):
            names.add(s.name)
        elif isinstance(s, Assignment):
            names.add(s.name)
    return names


def _arm_names(arm, scrutinee) -> set:
    """The names an arm introduces for its body or value: its binder, and
    the fields of a struct pattern when the matched value is bound (to the
    binder or to a variable scrutinee)."""
    if arm.ptype_kind == "_":
        return set()
    names = set()
    if arm.name is not None:
        names.add(arm.name)
    if (arm.name is not None or isinstance(scrutinee, Identifier)) \
            and arm.ptype_kind == "struct" and arm.pfields is not None:
        names.update(arm.pfields)
    return names


def _rewrite_block(stmts: list, new_names: dict, scope: set, on_assign):
    """Rewrite a block: a `var` hides its name for the statements after it,
    until the block ends."""
    local = set(scope)
    for s in stmts:
        _rewrite_names(s, new_names, local, on_assign)
        if isinstance(s, Assignment) and s.is_decl:
            local.add(s.name)


def _rewrite_names(node, new_names: dict, scope: set, on_assign):
    """Mutate `node` in place: a read of a name in `new_names` that `scope`
    does not hide takes its new name, and on_assign(node) handles an
    assignment to such a name and a `&` on one. Imports use it for a
    module's own top-level names (the target is renamed too) and for the
    names a file imports by destructuring (assigning one, or taking its
    address, is an error)."""
    if isinstance(node, Identifier):
        if node.name in new_names and node.name not in scope:
            node.name = new_names[node.name]
        return
    if isinstance(node, BinOp):
        _rewrite_names(node.left, new_names, scope, on_assign)
        _rewrite_names(node.right, new_names, scope, on_assign)
        return
    if isinstance(node, UnaryOp):
        if node.op == '&' and isinstance(node.operand, Identifier) \
                and node.operand.name in new_names and node.operand.name not in scope:
            on_assign(node)
        _rewrite_names(node.operand, new_names, scope, on_assign)
        return
    if isinstance(node, CallExpr):
        _rewrite_names(node.callee, new_names, scope, on_assign)
        for a in node.args:
            _rewrite_names(a, new_names, scope, on_assign)
        return
    if isinstance(node, IndexExpr):
        _rewrite_names(node.obj, new_names, scope, on_assign)
        _rewrite_names(node.index, new_names, scope, on_assign)
        return
    if isinstance(node, DotExpr):
        _rewrite_names(node.obj, new_names, scope, on_assign)
        return
    if isinstance(node, ArrayLit):
        for e in node.elements:
            _rewrite_names(e, new_names, scope, on_assign)
        return
    if isinstance(node, StructLit):
        for _, v in node.fields:
            _rewrite_names(v, new_names, scope, on_assign)
        return
    if isinstance(node, (FnDecl, ArrowFn)):
        sub = scope | set(node.params)
        if isinstance(node.body, list):
            _rewrite_block(node.body, new_names, sub, on_assign)
        else:
            _rewrite_names(node.body, new_names, sub, on_assign)
        return
    if isinstance(node, MatchExpr):
        _rewrite_names(node.scrutinee, new_names, scope, on_assign)
        for arm in node.arms:
            _rewrite_names(arm.value, new_names,
                           scope | _arm_names(arm, node.scrutinee), on_assign)
        return
    if isinstance(node, Assignment):
        _rewrite_names(node.expr, new_names, scope, on_assign)
        if not node.is_decl and node.name in new_names and node.name not in scope:
            on_assign(node)
        return
    if isinstance(node, ReturnStmt):
        if node.expr is not None:
            _rewrite_names(node.expr, new_names, scope, on_assign)
        return
    if isinstance(node, PrintStmt):
        _rewrite_names(node.expr, new_names, scope, on_assign)
        return
    if isinstance(node, MatchStmt):
        _rewrite_names(node.scrutinee, new_names, scope, on_assign)
        for arm in node.arms:
            _rewrite_block(arm.body, new_names,
                           scope | _arm_names(arm, node.scrutinee), on_assign)
        return
    if isinstance(node, IfStmt):
        _rewrite_names(node.condition, new_names, scope, on_assign)
        _rewrite_block(node.then_body, new_names, scope, on_assign)
        if node.else_body:
            _rewrite_block(node.else_body, new_names, scope, on_assign)
        return
    if isinstance(node, WhileStmt):
        _rewrite_names(node.condition, new_names, scope, on_assign)
        _rewrite_block(node.body, new_names, scope, on_assign)
        return
    if isinstance(node, ForInStmt):
        _rewrite_names(node.iterable, new_names, scope, on_assign)
        _rewrite_block(node.body, new_names, scope | {node.var_name}, on_assign)
        return
    if isinstance(node, Block):
        _rewrite_block(node.statements, new_names, scope, on_assign)
        return
    if isinstance(node, IndexAssign):
        _rewrite_names(node.obj, new_names, scope, on_assign)
        _rewrite_names(node.index, new_names, scope, on_assign)
        _rewrite_names(node.value, new_names, scope, on_assign)
        return
    if isinstance(node, DotAssign):
        _rewrite_names(node.obj, new_names, scope, on_assign)
        _rewrite_names(node.value, new_names, scope, on_assign)
        return
    if isinstance(node, DerefAssign):
        _rewrite_names(node.target, new_names, scope, on_assign)
        _rewrite_names(node.value, new_names, scope, on_assign)
        return
    # Literals — nothing to do


def _rename_module(stmts: list, mod_name: str) -> list:
    new_names = {n: f"__mod_{mod_name}__{n}" for n in _collect_top_names(stmts)}

    def rename_target(node):
        if isinstance(node, Assignment):
            node.name = new_names[node.name]

    for s in stmts:
        if isinstance(s, FnDecl):
            s.name = _mangle_top_name(mod_name, s.name)
            _rewrite_block(s.body, new_names, set(s.params), rename_target)
        elif isinstance(s, Assignment):
            s.name = _mangle_top_name(mod_name, s.name)
            _rewrite_names(s.expr, new_names, set(), rename_target)
    return stmts


def _module_canon(name: str, taken) -> str:
    """The name under which a module's declarations are renamed: the
    namespace name of the import that loads it first. Two modules can come
    under one name (two files named alike, one `as` name given to two
    files); the later one then gets `.2`, `.3`...: no name written with
    `as` holds a dot. Mirrors module_canon in compiler/imports.arrow."""
    if name not in taken:
        return name
    n = 2
    while f"{name}.{n}" in taken:
        n += 1
    return f"{name}.{n}"


def _main_rewrite(node, spaces: dict):
    """In one file, rewrite `mod.sym` DotExpr to a mangled Identifier.
    `spaces` maps each namespace of that file's imports to the name under
    which its module's declarations were renamed: a namespace name means
    something in the file that wrote it only. Returns the (possibly new) node."""
    if isinstance(node, DotExpr):
        if isinstance(node.obj, Identifier) and node.obj.name in spaces:
            return Identifier(name=f"__mod_{spaces[node.obj.name]}__{node.field}")
        node.obj = _main_rewrite(node.obj, spaces)
        return node
    if isinstance(node, BinOp):
        node.left = _main_rewrite(node.left, spaces)
        node.right = _main_rewrite(node.right, spaces)
        return node
    if isinstance(node, UnaryOp):
        node.operand = _main_rewrite(node.operand, spaces)
        return node
    if isinstance(node, CallExpr):
        node.callee = _main_rewrite(node.callee, spaces)
        node.args = [_main_rewrite(a, spaces) for a in node.args]
        return node
    if isinstance(node, IndexExpr):
        node.obj = _main_rewrite(node.obj, spaces)
        node.index = _main_rewrite(node.index, spaces)
        return node
    if isinstance(node, ArrayLit):
        node.elements = [_main_rewrite(e, spaces) for e in node.elements]
        return node
    if isinstance(node, StructLit):
        node.fields = [(k, _main_rewrite(v, spaces)) for (k, v) in node.fields]
        return node
    if isinstance(node, ArrowFn):
        if isinstance(node.body, list):
            for s in node.body:
                _main_rewrite_stmt(s, spaces)
        else:
            node.body = _main_rewrite(node.body, spaces)
        return node
    if isinstance(node, MatchExpr):
        node.scrutinee = _main_rewrite(node.scrutinee, spaces)
        for arm in node.arms:
            arm.value = _main_rewrite(arm.value, spaces)
        return node
    return node


def _main_rewrite_stmt(s, spaces: dict):
    """Walk a statement, rewriting `mod.sym` DotExpr to mangled Identifiers.
    Most cases mutate in place and return the same `s`. Bare-expression
    statements (the parser stores them as the raw expression node) need to
    return a possibly-new node, so callers must replace the slot in their
    list with the return value."""
    if isinstance(s, Assignment):
        s.expr = _main_rewrite(s.expr, spaces)
        return s
    if isinstance(s, ReturnStmt):
        if s.expr is not None:
            s.expr = _main_rewrite(s.expr, spaces)
        return s
    if isinstance(s, PrintStmt):
        s.expr = _main_rewrite(s.expr, spaces)
        return s
    if isinstance(s, MatchStmt):
        s.scrutinee = _main_rewrite(s.scrutinee, spaces)
        for arm in s.arms:
            for i, sub in enumerate(arm.body):
                arm.body[i] = _main_rewrite_stmt(sub, spaces)
        return s
    if isinstance(s, IfStmt):
        s.condition = _main_rewrite(s.condition, spaces)
        for i, sub in enumerate(s.then_body):
            s.then_body[i] = _main_rewrite_stmt(sub, spaces)
        if s.else_body:
            for i, sub in enumerate(s.else_body):
                s.else_body[i] = _main_rewrite_stmt(sub, spaces)
        return s
    if isinstance(s, WhileStmt):
        s.condition = _main_rewrite(s.condition, spaces)
        for i, sub in enumerate(s.body):
            s.body[i] = _main_rewrite_stmt(sub, spaces)
        return s
    if isinstance(s, ForInStmt):
        s.iterable = _main_rewrite(s.iterable, spaces)
        for i, sub in enumerate(s.body):
            s.body[i] = _main_rewrite_stmt(sub, spaces)
        return s
    if isinstance(s, FnDecl):
        for i, sub in enumerate(s.body):
            s.body[i] = _main_rewrite_stmt(sub, spaces)
        return s
    if isinstance(s, Block):
        for i, sub in enumerate(s.statements):
            s.statements[i] = _main_rewrite_stmt(sub, spaces)
        return s
    if isinstance(s, IndexAssign):
        s.obj = _main_rewrite(s.obj, spaces)
        s.index = _main_rewrite(s.index, spaces)
        s.value = _main_rewrite(s.value, spaces)
        return s
    if isinstance(s, DotAssign):
        s.obj = _main_rewrite(s.obj, spaces)
        s.value = _main_rewrite(s.value, spaces)
        return s
    if isinstance(s, DerefAssign):
        s.target = _main_rewrite(s.target, spaces)
        s.value = _main_rewrite(s.value, spaces)
        return s
    # Fallback: the parser returns bare expression statements (e.g. `foo();`,
    # `T.helper();`) as the raw expression node, not wrapped in a Stmt class.
    # Walk through _main_rewrite so DotExprs in them still get mangled.
    return _main_rewrite(s, spaces)


def _dirname(path: str) -> str:
    # Handle both Unix '/' and Windows '\\' so the resolver works on either
    # platform regardless of which separator the user typed.
    fwd = path.rfind("/")
    bwd = path.rfind("\\")
    i = max(fwd, bwd)
    return path[: i + 1] if i >= 0 else ""



# ── whole-program type + import resolution ──
_CONCRETE_KINDS = ("int", "float", "bool", "str", "array", "struct", "any", "fn")
_RESERVED_KINDS = {"", "_", "none", "fn", "union", "union_none", "ptr"} | set(_CONCRETE_KINDS)


def _ast_children(node):
    """Yield (owner, field, value) for every dataclass field of an AST node,
    flattening lists; owner+field let a caller reassign in place."""
    import dataclasses
    if not dataclasses.is_dataclass(node):
        return
    for f in dataclasses.fields(node):
        yield node, f.name, getattr(node, f.name)


class _TypeView:
    """Per-file resolver: own type decls + destructured type imports +
    namespace-qualified lookups. Resolution is transitive with cycle
    detection; results memoized."""

    def __init__(self, label, own, imported, ns_tables, terrors, views, memo):
        self.label = label            # file path for diagnostics; doubles as file id
        self.own = own                # name -> TypeDecl
        self.imported = imported      # bound name -> (owner_label, TypeDecl)
        self.ns_tables = ns_tables    # namespace -> (owner_label, {name -> TypeDecl})
        self.terrors = terrors
        self.views = views            # shared: label -> _TypeView, filled as files bind
        self.memo = memo              # shared: (label, name) -> (kind, pfields) or poison

    def _decl_for(self, name):
        """Return (owner_label, decl) — the file whose view governs the
        declaration's own right-hand side."""
        if "." in name:
            ns, base = name.split(".", 1)
            ent = self.ns_tables.get(ns)
            if ent is None:
                return None, None
            owner, table = ent
            d = table.get(base)
            return (owner, d) if d is not None else (owner, None)
        if name in self.own:
            return self.label, self.own[name]
        if name in self.imported:
            return self.imported[name]
        return None, None

    def resolve_name(self, name, stack=None):
        """name -> (kind, pfields) or None (unknown; caller reports)."""
        key = (self.label, name)
        if key in self.memo:
            return self.memo[key]
        if stack is None:
            stack = []
        if key in [e[0] for e in stack]:
            _, flabel, fline, fcol, fname = stack[0]
            self.terrors.append(f"{flabel}:{fline}:{fcol}: circular type alias '{fname}'")
            self.memo[key] = ("", None)   # error recorded; don't cascade
            return self.memo[key]
        olabel, decl = self._decl_for(name)
        if decl is None:
            return None  # caller reports unknown at its own site
        k, pf = decl.rhs_kind, decl.rhs_pfields
        if k not in _RESERVED_KINDS:
            owner = self.views.get(olabel, self)
            sub = owner.resolve_name(
                k, stack + [(key, olabel, decl.line, decl.col, name)])
            if sub is None:
                self.terrors.append(
                    f"{olabel}:{decl.line}:{decl.col}: unknown type '{k}'")
                self.memo[key] = ("", None)   # error recorded; don't cascade
                return self.memo[key]
            k, pf = sub
        self.memo[key] = (k, pf)
        return (k, pf)

    def spec_kinds(self, spec, env, depth=0):
        """The kinds a value of a type spec can have: a set, or None when
        any kind fits (any, a type parameter left open, an unknown name).
        env: type parameter -> kinds."""
        out = set()
        for m in spec:
            ks = self._member_kinds(m, env, depth)
            if ks is None:
                return None
            out |= ks
        return frozenset(out)

    def _member_kinds(self, m, env, depth):
        if isinstance(m, str):
            return None if m == "any" else frozenset([m])
        if m[0] == "struct":
            return frozenset(["struct"])
        if m[0] == "ptr":
            return frozenset(["ptr"])
        if m[0] == "param":
            return env.get(m[1])
        if m[0] == "group":
            return self.spec_kinds(m[1], env, depth)
        owner, decl, env2 = self._enter_alias(m, env, depth)
        if decl is None:
            return None
        return owner.spec_kinds(decl.rhs_spec, env2, depth + 1)

    def _enter_alias(self, m, env, depth):
        """For a ("use", name, args) member: the view of the file that
        declares the name, its declaration, and its parameters bound to
        the kinds of the arguments."""
        _, name, args = m
        olabel, decl = self._decl_for(name)
        if decl is None or decl.rhs_spec is None or depth > 32:
            return self, None, {}
        owner = self.views.get(olabel, self)
        env2 = {}
        for i, tp in enumerate(decl.tparams or []):
            env2[tp] = self.spec_kinds(args[i], env, depth + 1) if i < len(args) else None
        return owner, decl, env2

    def struct_field_kinds(self, m, env=None, depth=0):
        """For a spec member that is a struct type, directly or through
        alias names: field -> kinds its values can have. None otherwise."""
        env = env or {}
        if isinstance(m, tuple) and m[0] == "struct":
            return {fname: self.spec_kinds(fs, env, depth) for fname, fs in m[1]}
        if isinstance(m, tuple) and m[0] == "group" and len(m[1]) == 1:
            return self.struct_field_kinds(m[1][0], env, depth)
        if isinstance(m, tuple) and m[0] == "use":
            owner, decl, env2 = self._enter_alias(m, env, depth)
            if decl is None or len(decl.rhs_spec) != 1:
                return None
            return owner.struct_field_kinds(decl.rhs_spec[0], env2, depth + 1)
        return None

    def union_tests(self, spec, env=None, args=None, depth=0):
        """The members of a union type spec as tests on a value: one
        (kind, field names, field -> kinds) per member, field names None
        when the kind alone decides. None when any value fits.
        env: type parameter -> kinds; args: type parameter -> the
        (spec, view, env, args) of the argument it stands for."""
        env = env or {}
        args = args or {}
        out = []
        for m in spec:
            if isinstance(m, str):
                if m == "any":
                    return None
                sub = [(m, None, None)]
            elif m[0] == "struct":
                sub = [("struct", [f for f, _ in m[1]],
                        {f: self.spec_kinds(fs, env, depth) for f, fs in m[1]})]
            elif m[0] == "ptr":
                sub = [(self.kind_text([m], self._bound_kinds(args), depth), None, None)]
            elif m[0] == "param":
                bound = args.get(m[1])
                if bound is None:
                    return None
                aspec, aview, aenv, aargs = bound
                sub = aview.union_tests(aspec, aenv, aargs, depth + 1)
            elif m[0] == "group":
                sub = self.union_tests(m[1], env, args, depth)
            else:
                owner, decl, env2 = self._enter_alias(m, env, depth)
                if decl is None:
                    return None
                args2 = {tp: (m[2][i], self, env, args)
                         for i, tp in enumerate(decl.tparams or []) if i < len(m[2])}
                sub = owner.union_tests(decl.rhs_spec, env2, args2, depth + 1)
            if sub is None:
                return None
            out.extend(sub)
        return out

    def kind_text(self, spec, env=None, depth=0):
        """The kind of a variable of this type, as the kind checks name it
        (see _kind_is_exact): a kind name, "union" for a union, "any" for
        any and for a type parameter that stands for itself, "ptr<...>"
        for a pointer type. None for an unknown name. env: type parameter
        -> kind text."""
        env = env or {}
        if spec is None or depth > 32:
            return None
        if len(spec) != 1:
            return "union"
        m = spec[0]
        if isinstance(m, str):
            return m
        if m[0] == "struct":
            return "struct"
        if m[0] == "param":
            return env.get(m[1]) or "any"
        if m[0] == "group":
            return self.kind_text(m[1], env, depth)
        if m[0] == "ptr":
            target = self.kind_text(m[1], env, depth)
            return "ptr" if target is None else f"ptr<{target}>"
        _, name, args = m
        olabel, decl = self._decl_for(name)
        if decl is None or decl.rhs_spec is None:
            return None
        owner = self.views.get(olabel, self)
        env2 = {tp: (self.kind_text(args[i], env, depth + 1) if i < len(args) else None)
                for i, tp in enumerate(decl.tparams or [])}
        return owner.kind_text(decl.rhs_spec, env2, depth + 1)

    def _bound_kinds(self, args):
        """For union_tests: each type parameter with the kind text of the
        argument it stands for."""
        return {tp: aview.kind_text(aspec, aview._bound_kinds(aargs))
                for tp, (aspec, aview, _aenv, aargs) in (args or {}).items()}

    def ptr_kind(self, kind, spec):
        """An annotation kind once names are resolved: a pointer type is
        its full kind text."""
        if kind != "ptr":
            return kind
        return self.kind_text(spec) or "ptr"

    def alias_fn_sig(self, name, depth=0):
        """The signature of a fn type reached through alias names, or None."""
        _, decl = self._decl_for(name)
        if decl is None or depth > 32:
            return None
        if decl.rhs_sig is not None:
            return decl.rhs_sig
        if decl.rhs_kind not in _RESERVED_KINDS:
            return self.alias_fn_sig(decl.rhs_kind, depth + 1)
        return None

    def resolve_sig(self, sig, depth=0):
        """Kind names inside a signature resolve like annotations; a name
        for a fn type becomes that type's signature."""
        params, ret = sig
        return ([self._resolve_sig_type(t, depth) for t in params],
                self._resolve_sig_type(ret, depth))

    def _resolve_sig_type(self, t, depth):
        if isinstance(t, tuple):
            return self.resolve_sig(t, depth + 1)
        nk = self.ann_kind(t)[0]
        if nk == "fn" and t != "fn" and depth < 32:
            s = self.alias_fn_sig(t)
            if s is not None:
                return self.resolve_sig(s, depth + 1)
        return nk

    def ann_kind(self, k):
        """Annotation kind head: reserved values pass through; names resolve
        then filter to the concrete set exactly as annotation parsing did."""
        if k in _RESERVED_KINDS:
            return k, True
        r = self.resolve_name(k)
        if r is None:
            return "", False
        rk = r[0]
        return (rk if rk in _CONCRETE_KINDS or rk == "ptr" else ""), True


def _check_type_uses(uses, own_types, view):
    """Arity / not-generic / shadowing for every Name<...> written in a
    file, and unknown names among type arguments. A generic alias's own
    right-hand side is checked with its parameters in scope."""
    def check(use, params_in_scope):
        if use.name.startswith("<param>"):
            tp = use.name[len("<param>"):]
            if view._decl_for(tp)[1] is not None:
                view.terrors.append(
                    f"{view.label}:{use.line}:{use.col}: type parameter '{tp}' shadows a type")
            return
        for a in use.args:
            if isinstance(a, str):
                if (a not in _RESERVED_KINDS and a not in params_in_scope
                        and view._decl_for(a)[1] is None):
                    view.terrors.append(
                        f"{view.label}:{use.line}:{use.col}: unknown type '{a}'")
        if use.name in params_in_scope:
            if use.args:
                view.terrors.append(
                    f"{view.label}:{use.line}:{use.col}: type '{use.name}' is not generic")
            return
        if use.name == "ptr":
            if len(use.args) != 1:
                view.terrors.append(
                    f"{view.label}:{use.line}:{use.col}: type 'ptr' expects 1 type argument but got {len(use.args)}")
            return
        if use.name in _RESERVED_KINDS:
            return
        _, decl = view._decl_for(use.name)
        if decl is None:
            return          # the annotation walk reports unknown names
        want = len(decl.tparams or [])
        got = len(use.args)
        if want == 0 and got > 0:
            view.terrors.append(
                f"{view.label}:{use.line}:{use.col}: type '{use.name}' is not generic")
        elif want != got:
            noun = "type argument" if want == 1 else "type arguments"
            view.terrors.append(
                f"{view.label}:{use.line}:{use.col}: type '{use.name}' expects {want} {noun} but got {got}")

    for use in uses:
        check(use, ())
    for decl in own_types.values():
        for use in (decl.type_uses or []):
            check(use, tuple(decl.tparams or []))
        for tp in (decl.tparams or []):
            if view._decl_for(tp)[1] is not None:
                view.terrors.append(
                    f"{view.label}:{decl.line}:{decl.col}: type parameter '{tp}' shadows a type")


def _union_tests_of(view, spec):
    """The tests for an annotation that is a union once its alias names
    are expanded; None for any other annotation."""
    if spec is None:
        return None
    tests = view.union_tests(spec)
    return tests if tests is not None and len(tests) > 1 else None


def _walk_types(node, view, seen):
    """Resolve every stored annotation/arm kind under node, in place."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, list):
        for x in node:
            _walk_types(x, view, seen)
        return
    if isinstance(node, Assignment):
        if node.type_kind not in _RESERVED_KINDS:
            tname = node.type_kind
            nk, ok = view.ann_kind(tname)
            if not ok:
                view.terrors.append(
                    f"{view.label}:{node.line}:{node.col}: unknown type '{tname}'")
            node.type_kind = nk
            if nk == "fn" and node.type_sig is None:
                node.type_sig = view.alias_fn_sig(tname)
        node.type_kind = view.ptr_kind(node.type_kind, node.type_spec)
        if node.type_sig is not None:
            node.type_sig = view.resolve_sig(node.type_sig)
        node.type_tests = _union_tests_of(view, node.type_spec)
    if isinstance(node, (FnDecl, ArrowFn)):
        if node.param_kinds:
            sigs = list(node.param_sigs) if node.param_sigs else [None] * len(node.param_kinds)
            for i, pk in enumerate(node.param_kinds):
                if pk not in _RESERVED_KINDS:
                    nk, ok = view.ann_kind(pk)
                    if not ok:
                        view.terrors.append(f"{view.label}: unknown type '{pk}'")
                    node.param_kinds[i] = nk
                    if nk == "fn" and sigs[i] is None:
                        sigs[i] = view.alias_fn_sig(pk)
                if node.param_specs:
                    node.param_kinds[i] = view.ptr_kind(node.param_kinds[i], node.param_specs[i])
                if sigs[i] is not None:
                    sigs[i] = view.resolve_sig(sigs[i])
            node.param_sigs = sigs
            if node.param_specs:
                tests = [_union_tests_of(view, sp) for sp in node.param_specs]
                node.param_tests = tests if any(t is not None for t in tests) else None
        if node.ret_kind not in _RESERVED_KINDS:
            rname = node.ret_kind
            nk, ok = view.ann_kind(rname)
            if not ok:
                view.terrors.append(f"{view.label}: unknown type '{rname}'")
            node.ret_kind = nk
            if nk == "fn" and node.ret_sig is None:
                node.ret_sig = view.alias_fn_sig(rname)
        node.ret_kind = view.ptr_kind(node.ret_kind, node.ret_spec)
        if node.ret_sig is not None:
            node.ret_sig = view.resolve_sig(node.ret_sig)
        node.ret_tests = _union_tests_of(view, node.ret_spec)
    if isinstance(node, (MatchArm, MatchExprArm)):
        if node.pspec is not None:
            node.pfield_kinds = view.struct_field_kinds(node.pspec)
        if node.ptype_kind not in _RESERVED_KINDS                 and node.lit_kind is None:
            r = view.resolve_name(node.ptype_kind)
            if r is None:
                view.terrors.append(
                    f"{view.label}: unknown type '{node.ptype_kind}'")
                node.ptype_kind = ""
            else:
                node.ptype_kind, node.pfields = r[0], r[1]
        if node.pspec is not None:
            node.ptype_kind = view.ptr_kind(node.ptype_kind, [node.pspec])
    for _, _, v in _ast_children(node):
        _walk_types(v, view, seen)


def _collect_ns_refs(node, acc, seen):
    """Collect (namespace, field) for every DotExpr whose head is a bare
    Identifier — validated against module export sets before mangling."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, list):
        for x in node:
            _collect_ns_refs(x, acc, seen)
        return
    if isinstance(node, DotExpr) and isinstance(node.obj, Identifier):
        acc.append((node.obj.name, node.field))
    for _, _, v in _ast_children(node):
        _collect_ns_refs(v, acc, seen)

def resolve_imports(stmts: list, main_path: str, main_uses: list = None):
    """Two phases: load every reachable module, then resolve types and
    destructured imports, then emit dependencies-first (post-order of the
    import graph, back-edges skipped). Returns (stmts, errors, type_errors)."""
    errors = []
    terrors = []
    all_paths = []          # dedup
    path_canonical = {}     # path → the module's name (_module_canon)
    records = {}            # resolved path → module record
    work = []               # list of (relative_path, raw_path, name, importer_edges)

    # Search-path fallback: lang.py's own directory contains the std/ tree,
    # so an import that doesn't resolve relative to the importing file can
    # still find a stdlib module under <lang.py's dir>/<raw_path>.arrow.
    # Matches the compiler-side fallback (dirname(args(-1))).
    _STDLIB_DIR = _dirname(os.path.abspath(__file__))

    # Seed from main file's imports.
    main_dir = _dirname(main_path)
    filtered_main = []
    main_types = {}
    main_edges = []   # (resolved-or-primary path, ns, items, line, col)
    for s in stmts:
        if isinstance(s, ImportStmt):
            slot = [None, s.name, s.items or [], s.line, s.col]
            main_edges.append(slot)
            work.append((main_dir + s.path + ".arrow", s.path, s.name, slot))
        elif isinstance(s, TypeDecl):
            main_types[s.name] = s
        else:
            filtered_main.append(s)

    while work:
        primary_path, raw_path, name, slot = work.pop()
        # Resolve: relative-to-importer first, then exe-dir fallback.
        resolved_path = primary_path
        sub_src = None
        if os.path.exists(primary_path):
            with open(primary_path, encoding="utf-8") as f:
                sub_src = f.read()
        else:
            fb_path = _STDLIB_DIR + raw_path + ".arrow"
            if os.path.exists(fb_path):
                resolved_path = fb_path
                with open(fb_path, encoding="utf-8") as f:
                    sub_src = f.read()
        if sub_src is None:
            errors.append(f"import: file not found: {primary_path}")
            continue
        slot[0] = resolved_path
        if resolved_path in all_paths:
            continue
        all_paths.append(resolved_path)
        name = _module_canon(name, path_canonical.values())
        path_canonical[resolved_path] = name
        try:
            sub_tokens = Lexer(sub_src).tokenize()
            sub_parser = Parser(sub_tokens, src_file=resolved_path)
            sub_program = sub_parser.parse()
            sub_stmts = sub_program.statements
            errors.extend(sub_parser.errors)
            if sub_parser.errors:
                continue
        except (LexerError, ParseError) as e:
            errors.append(f"{resolved_path}: {e}")
            continue

        errors.extend(_validate_module(sub_stmts, resolved_path))

        sub_dir = _dirname(resolved_path)
        new_filtered = []
        sub_types = {}
        sub_edges = []
        for s in sub_stmts:
            if isinstance(s, ImportStmt):
                sslot = [None, s.name, s.items or [], s.line, s.col]
                sub_edges.append(sslot)
                work.append((sub_dir + s.path + ".arrow", s.path, s.name, sslot))
            elif isinstance(s, TypeDecl):
                sub_types[s.name] = s
            else:
                new_filtered.append(s)
        records[resolved_path] = {
            "label": resolved_path, "canon": name, "stmts": new_filtered,
            "types": sub_types, "edges": sub_edges,
            "uses": sub_program.type_uses or [],
            "values": _collect_top_names(new_filtered),
        }

    # ── per-file resolution: type views, destructured bindings, checks ──
    def file_pass(label, stmts_list, types, edges, own_values):
        own_decls = set()
        for s in stmts_list:
            if isinstance(s, FnDecl):
                own_decls.add(s.name)
            elif isinstance(s, Assignment) and s.is_decl:
                own_decls.add(s.name)
        ns_tables = {}
        imported_types = {}
        bindmap = {}
        bind_src = {}
        file_errors = []
        for (rp, ns, items, iline, icol) in edges:
            if rp is None:
                continue
            rec = records.get(rp)
            if rec is None:
                continue
            canon = path_canonical.get(rp, ns)
            ns_tables[ns] = (rec["label"], rec["types"])
            for (orig, bound) in items:
                is_val = orig in rec["values"]
                is_typ = orig in rec["types"]
                if not is_val and not is_typ:
                    file_errors.append(f"{label}:{iline}:{icol}: import error: "
                                       f"'{orig}' not found in module {rec['label']}")
                    continue
                key = (rp, orig)
                if bound in bind_src and bind_src[bound] != key:
                    file_errors.append(f"{label}:{iline}:{icol}: import error: "
                                       f"'{bound}' already imported from {records[bind_src[bound][0]]['label']}")
                    continue
                if bound in own_decls or bound in types:
                    file_errors.append(f"{label}:{iline}:{icol}: import error: "
                                       f"'{bound}' collides with a declaration in this file")
                    continue
                bind_src[bound] = key
                if is_typ:
                    imported_types[bound] = (rec["label"], rec["types"][orig])
                if is_val:
                    bindmap[bound] = f"__mod_{canon}__{orig}"
        view = _TypeView(label, types, imported_types, ns_tables, terrors,
                         views_by_label, shared_memo)
        views_by_label[label] = view
        pending_walks.append((stmts_list, view))
        pending_refs.append((label, stmts_list, bindmap, edges, ns_tables, file_errors))

    def file_refs(label, stmts_list, bindmap, edges, ns_tables, file_errors):
        """Runs once the types of every file have resolved: by then an
        arm's pattern fields are known, and they can hide an import. A
        file's import errors stay together, after those of file_pass."""
        def reject_assign(node):
            if isinstance(node, UnaryOp):
                file_errors.append(f"{label}:{node.line}:{node.col}: import error: "
                                   f"cannot take the address of imported '{node.operand.name}'")
                return
            file_errors.append(f"{label}:{node.line}:{node.col}: "
                               f"import error: cannot assign to imported '{node.name}'")

        if bindmap:
            _rewrite_block(stmts_list, bindmap, set(), reject_assign)
        # Namespace member validation (values or types both count as found).
        refs = []
        _collect_ns_refs(stmts_list, refs, set())
        for (ns, field) in refs:
            ent = ns_tables.get(ns)
            if ent is None:
                continue
            rp = None
            for (erp, ens, _i, _l, _c) in edges:
                if ens == ns and erp is not None:
                    rp = erp
                    break
            rec = records.get(rp)
            if rec and field not in rec["values"] and field not in rec["types"]:
                file_errors.append(f"{label}: import error: "
                                   f"'{field}' not found in module {rec['label']}")
        errors.extend(file_errors)

    views_by_label = {}
    shared_memo = {}
    pending_walks = []
    pending_refs = []
    for rp, rec in records.items():
        file_pass(rec["label"], rec["stmts"], rec["types"], rec["edges"],
                  rec["values"])
    file_pass(main_path, filtered_main, main_types, main_edges,
              _collect_top_names(filtered_main))
    for _wstmts, _wview in pending_walks:
        _walk_types(_wstmts, _wview, set())
    for _refs in pending_refs:
        file_refs(*_refs)
    for rp, rec in records.items():
        _check_type_uses(rec["uses"], rec["types"], views_by_label[rec["label"]])
    _check_type_uses(main_uses or [], main_types, views_by_label[main_path])

    # ── emission: dependencies first, each module once, back-edges skipped ──
    def rewrite_spaces(stmts_list, edges):
        """What goes through a namespace of this file's imports."""
        spaces = {}
        for (rp, ns, _i, _l, _c) in edges:
            if rp in records and ns not in spaces:
                spaces[ns] = records[rp]["canon"]
        for i, s in enumerate(stmts_list):
            stmts_list[i] = _main_rewrite_stmt(s, spaces)

    for rp, rec in records.items():
        _rename_module(rec["stmts"], rec["canon"])
        rewrite_spaces(rec["stmts"], rec["edges"])
    rewrite_spaces(filtered_main, main_edges)
    accumulated = []
    emitted = set()
    visiting = set()

    def emit(rp):
        if rp in emitted or rp in visiting:
            return
        visiting.add(rp)
        rec = records[rp]
        for (dep, _ns, _i, _l, _c) in rec["edges"]:
            if dep is not None and dep in records:
                emit(dep)
        visiting.discard(rp)
        emitted.add(rp)
        accumulated.extend(rec["stmts"])

    for (dep, _ns, _i, _l, _c) in main_edges:
        if dep is not None and dep in records:
            emit(dep)
    combined = accumulated + filtered_main
    return combined, errors, terrors


# ─────────────────────────────────────────────
#  RUN / REPL / MAIN
# ─────────────────────────────────────────────
def run_source(source: str, src_file: str = "<input>") -> Interpreter:
    tokens = Lexer(source).tokenize()
    parser = Parser(tokens, src_file=src_file)
    program = parser.parse()
    if parser.errors:
        for e in parser.errors:
            print(e)
        print("--")
        print(f"{len(parser.errors)} parse error(s). Compilation aborted.")
        sys.exit(1)
    interp = Interpreter()
    interp.run(program)
    return interp


def _paths_return(body) -> bool:
    """True when every path through this statement list returns a value.
    Conservative: while/for never guarantee; match guarantees only with
    a catch-all arm; if needs both branches."""
    for st in body:
        if isinstance(st, ReturnStmt):
            return st.expr is not None and st.expr is not False
        if isinstance(st, IfStmt):
            if st.else_body and _paths_return(st.then_body) \
                    and _paths_return(st.else_body):
                return True
        if isinstance(st, MatchStmt):
            arms = st.arms
            if arms and all(_paths_return(a.body) for a in arms) \
                    and any(getattr(a, "ptype_kind", "") == "_"
                            and not getattr(a, "lit_kind", None)
                            for a in arms):
                return True
    return False


def _check_totality(stmts) -> list:
    """Collect 1.10 violations over every FnDecl / block-bodied ArrowFn."""
    errors = []

    def scan_fn(name, body, ret_kind):
        has_val, has_bare = False, False
        def walk(n):
            nonlocal has_val, has_bare
            if n is None or isinstance(n, (str, int, float, bool)):
                return
            if isinstance(n, list):
                for x in n:
                    walk(x)
                return
            if isinstance(n, ReturnStmt):
                if n.expr is not None and n.expr is not False:
                    has_val = True
                else:
                    has_bare = True
                return
            if isinstance(n, (FnDecl, ArrowFn)):
                return
            for v in getattr(n, "__dict__", {}).values():
                walk(v)
        for s in body:
            walk(s)
        if ret_kind == "union_none":
            return    # declared nullable: mixed paths are legal
        if has_val and (has_bare or not _paths_return(body)):
            errors.append(
                f"'{_user_name(name)}' returns a value on some paths but "
                f"none on others; annotate ': T | none' or "
                f"return on every path")

    def find(n):
        if n is None or isinstance(n, (str, int, float, bool)):
            return
        if isinstance(n, list):
            for x in n:
                find(x)
            return
        if isinstance(n, FnDecl):
            scan_fn(n.name, n.body, n.ret_kind)
            find(n.body)
            return
        if isinstance(n, ArrowFn):
            if isinstance(n.body, list):
                scan_fn("<arrow fn>", n.body,
                        getattr(n, "ret_kind", ""))
                find(n.body)
            return
        for v in getattr(n, "__dict__", {}).values():
            find(v)

    find(stmts)
    return errors


def run_file(filepath: str) -> Interpreter:
    """Like run_source but with import resolution rooted at the given file."""
    with open(filepath, encoding="utf-8") as f:
        source = f.read()
    tokens = Lexer(source).tokenize()
    parser = Parser(tokens, src_file=filepath)
    program = parser.parse()
    # Parse errors take priority — type errors and import errors on a
    # malformed AST aren't useful, so report parse issues and stop.
    if parser.errors:
        for e in parser.errors:
            print(e)
        print("--")
        print(f"{len(parser.errors)} parse error(s). Compilation aborted.")
        sys.exit(1)
    resolved, errs, resolve_terrs = resolve_imports(program.statements, filepath,
                                                     program.type_uses)
    # `errs` may contain parser errors from imported files; classify them.
    parse_errs = [e for e in errs if ": parse error: " in e]
    other_errs = [e for e in errs if ": parse error: " not in e]
    if parse_errs:
        for e in parse_errs:
            print(e)
        print("--")
        print(f"{len(parse_errs)} parse error(s). Compilation aborted.")
        sys.exit(1)
    if other_errs:
        for e in other_errs:
            print(e)
        print("--")
        print(f"{len(other_errs)} import error(s). Compilation aborted.")
        sys.exit(1)
    type_errs = resolve_terrs + _check_totality(resolved)
    if type_errs:
        for e in type_errs:
            print(e)
        print("--")
        print(f"{len(type_errs)} type error(s). Compilation aborted.")
        sys.exit(1)
    interp = Interpreter()
    interp.run(Program(resolved))
    return interp


def repl():
    print("Arrow Lang v0.4 — Type 'exit' to quit")
    print("─" * 40)
    interp = Interpreter()
    while True:
        try:
            line = input(">> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if line.strip() in ("exit", "quit"):
            print("Bye!"); break
        if not line.strip(): continue
        try:
            tokens = Lexer(line).tokenize()
            program = Parser(tokens).parse()
            interp.run(program)
        except (LexerError, ParseError, RuntimeError_) as e:
            print(f"Error: {e}")


def main():
    sys.setrecursionlimit(10000)
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        try:
            run_file(filepath)
        except FileNotFoundError:
            print(f"File not found: {filepath}")
            sys.exit(1)
        except (LexerError, ParseError, RuntimeError_) as e:
            print(f"Error: {e}")
            sys.exit(1)
    else:
        repl()


if __name__ == "__main__":
    main()