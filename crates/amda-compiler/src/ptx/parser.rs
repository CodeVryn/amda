//! Recursive-descent parser for NVIDIA PTX modules, `.func` helpers, and `.entry` kernels.

use crate::error::CompileError;
use crate::ptx::ast::{
    PtxConstDecl, PtxFunc, PtxInstruction, PtxKernel, PtxLocalDecl, PtxModule, PtxOperand,
    PtxParam, PtxPredicate, PtxRegDecl, PtxSharedDecl, PtxStatement, PtxType,
};
use crate::ptx::lexer::{tokenize, Span, Token, TokenKind};
use std::collections::HashMap;

/// Parses PTX assembly source text into a [`PtxModule`].
pub fn parse_ptx(src: &str) -> Result<PtxModule, CompileError> {
    let tokens = tokenize(src)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        next_scope_id: 1,
        reg_scopes: Vec::new(),
    };
    parser.parse_module()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    next_scope_id: usize,
    reg_scopes: Vec<HashMap<String, String>>,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always emits Eof"))
    }

    fn peek_next(&self) -> Option<&Token> {
        self.tokens.get(self.pos + 1)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Eof)
    }

    fn err<T>(&self, span: Span, msg: impl Into<String>) -> Result<T, CompileError> {
        Err(CompileError::ParseError {
            line: span.line,
            col: span.col,
            message: msg.into(),
        })
    }

    fn expect_ident(&mut self) -> Result<String, CompileError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Ident(s) => Ok(s),
            _ => self.err(tok.span, format!("expected identifier, got {:?}", tok.kind)),
        }
    }

    fn expect_u32(&mut self) -> Result<u32, CompileError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Int(v) => u32::try_from(v).map_err(|_| CompileError::ParseError {
                line: tok.span.line,
                col: tok.span.col,
                message: "integer out of u32 range".to_owned(),
            }),
            _ => self.err(tok.span, format!("expected integer, got {:?}", tok.kind)),
        }
    }

    fn expect_kind(
        &mut self,
        check: impl Fn(&TokenKind) -> bool,
        expected: &str,
    ) -> Result<Token, CompileError> {
        let tok = self.advance();
        if check(&tok.kind) {
            Ok(tok)
        } else {
            self.err(tok.span, format!("expected {expected}, got {:?}", tok.kind))
        }
    }

    fn parse_module(&mut self) -> Result<PtxModule, CompileError> {
        let mut version = "7.0".to_owned();
        let mut target = "sm_80".to_owned();
        let mut address_size = 64u32;
        let mut shared_decls = Vec::new();
        let mut const_decls = Vec::new();
        let mut funcs = Vec::new();
        let mut kernels = Vec::new();

        while !self.at_eof() {
            let tok = self.peek().clone();
            match &tok.kind {
                TokenKind::Directive(d) => match d.as_str() {
                    ".version" => {
                        self.advance();
                        let vtok = self.advance();
                        version = match vtok.kind {
                            TokenKind::Float(_, raw) => raw,
                            TokenKind::Int(v) => v.to_string(),
                            _ => {
                                return self.err(vtok.span, "expected PTX version number");
                            }
                        };
                    }
                    ".target" => {
                        self.advance();
                        target = self.expect_ident()?;
                        while matches!(self.peek().kind, TokenKind::Comma) {
                            self.advance();
                            self.advance();
                        }
                    }
                    ".address_size" => {
                        self.advance();
                        address_size = self.expect_u32()?;
                    }
                    ".file" => {
                        self.advance();
                        self.skip_file_directive()?;
                    }
                    ".loc" => {
                        self.advance();
                        self.skip_loc_directive()?;
                    }
                    ".section" => {
                        self.advance();
                        self.skip_section_directive();
                    }
                    ".visible" | ".weak" | ".extern" | ".common" => {
                        let mut is_extern = d == ".extern";
                        let mut is_visible = d == ".visible";
                        self.advance();
                        while let TokenKind::Directive(qual) = &self.peek().kind {
                            match qual.as_str() {
                                ".visible" => {
                                    is_visible = true;
                                    self.advance();
                                }
                                ".extern" => {
                                    is_extern = true;
                                    self.advance();
                                }
                                ".weak" | ".common" => {
                                    self.advance();
                                }
                                _ => break,
                            }
                        }
                        if matches!(&self.peek().kind, TokenKind::Directive(next) if next == ".entry")
                        {
                            self.advance();
                            kernels.push(self.parse_kernel(is_visible)?);
                        } else if matches!(&self.peek().kind, TokenKind::Directive(next) if next == ".func")
                        {
                            self.advance();
                            if let Some(f) = self.parse_func(is_visible)? {
                                funcs.push(f);
                            }
                        } else if matches!(&self.peek().kind, TokenKind::Directive(next) if next == ".shared")
                        {
                            self.advance();
                            shared_decls.push(self.parse_shared_decl(is_extern)?);
                        } else if matches!(
                            &self.peek().kind,
                            TokenKind::Directive(next) if next == ".const" || next == ".global"
                        ) {
                            let is_global = matches!(
                                &self.advance().kind,
                                TokenKind::Directive(next) if next == ".global"
                            );
                            const_decls.push(self.parse_const_decl(is_extern, is_global)?);
                        } else {
                            self.skip_until_semicolon();
                        }
                    }
                    ".entry" => {
                        self.advance();
                        kernels.push(self.parse_kernel(false)?);
                    }
                    ".shared" => {
                        self.advance();
                        shared_decls.push(self.parse_shared_decl(false)?);
                    }
                    ".const" => {
                        self.advance();
                        const_decls.push(self.parse_const_decl(false, false)?);
                    }
                    ".global" => {
                        self.advance();
                        const_decls.push(self.parse_const_decl(false, true)?);
                    }
                    ".func" => {
                        self.advance();
                        if let Some(f) = self.parse_func(false)? {
                            funcs.push(f);
                        }
                    }
                    _ => {
                        self.advance();
                        self.skip_until_semicolon();
                    }
                },
                TokenKind::Semicolon => {
                    self.advance();
                }
                _ => {
                    return self.err(
                        tok.span,
                        format!("unexpected top-level token {:?}", tok.kind),
                    );
                }
            }
        }

        Ok(PtxModule {
            version,
            target,
            address_size,
            shared_decls,
            const_decls,
            funcs,
            kernels,
        })
    }

    fn skip_until_semicolon(&mut self) {
        while !self.at_eof() {
            if matches!(self.advance().kind, TokenKind::Semicolon) {
                break;
            }
        }
    }

    fn skip_file_directive(&mut self) -> Result<(), CompileError> {
        let _file_idx = self.expect_u32()?;
        let _filename = self.expect_kind(|k| matches!(k, TokenKind::StringLit(_)), "filename")?;
        while matches!(self.peek().kind, TokenKind::Comma) {
            self.advance();
            let _ = self.advance();
        }
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.advance();
        }
        Ok(())
    }

    fn skip_loc_directive(&mut self) -> Result<(), CompileError> {
        let _file_idx = self.expect_u32()?;
        let _line = self.expect_u32()?;
        let _col = self.expect_u32()?;
        while matches!(self.peek().kind, TokenKind::Comma) {
            self.advance();
            let attr = self.expect_ident()?;
            match attr.as_str() {
                "function_name" => {
                    let _ = self.advance();
                    if matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) {
                        self.advance();
                        let _ = self.advance();
                    }
                }
                "inlined_at" => {
                    let _ = self.expect_u32()?;
                    let _ = self.expect_u32()?;
                    let _ = self.expect_u32()?;
                }
                "is_stmt" | "discriminator" => {
                    let _ = self.expect_u32()?;
                }
                _ => {}
            }
        }
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.advance();
        }
        Ok(())
    }

    fn skip_section_directive(&mut self) {
        while !self.at_eof()
            && !matches!(self.peek().kind, TokenKind::LBrace | TokenKind::Semicolon)
        {
            self.advance();
        }
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.advance();
            return;
        }
        if matches!(self.peek().kind, TokenKind::LBrace) {
            self.advance();
            let mut depth = 1usize;
            while !self.at_eof() && depth > 0 {
                match self.advance().kind {
                    TokenKind::LBrace => depth += 1,
                    TokenKind::RBrace => depth -= 1,
                    _ => {}
                }
            }
        }
    }

    fn parse_ntid_triple(&mut self) -> Result<[u32; 3], CompileError> {
        let x = self.expect_u32()?;
        let mut y = 1u32;
        let mut z = 1u32;
        if matches!(self.peek().kind, TokenKind::Comma) {
            self.advance();
            y = self.expect_u32()?;
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.advance();
                z = self.expect_u32()?;
            }
        }
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.advance();
        }
        Ok([x, y, z])
    }

    fn parse_func_param_list(&mut self) -> Result<Vec<PtxParam>, CompileError> {
        self.expect_kind(|k| matches!(k, TokenKind::LParen), "'('")?;
        let mut params = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            if self.at_eof() {
                return self.err(self.peek().span, "unterminated function parameter list");
            }
            params.push(self.parse_param_or_reg_param()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect_kind(|k| matches!(k, TokenKind::RParen), "')'")?;
        Ok(params)
    }

    fn parse_func(&mut self, visible: bool) -> Result<Option<PtxFunc>, CompileError> {
        let ret_params = if matches!(self.peek().kind, TokenKind::LParen) {
            self.parse_func_param_list()?
        } else {
            Vec::new()
        };

        let name = self.expect_ident()?;
        let in_params = if matches!(self.peek().kind, TokenKind::LParen) {
            self.parse_func_param_list()?
        } else {
            Vec::new()
        };

        while !matches!(
            self.peek().kind,
            TokenKind::LBrace | TokenKind::Semicolon | TokenKind::Eof
        ) {
            self.advance();
        }
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.advance();
            return Ok(None);
        }

        self.expect_kind(|k| matches!(k, TokenKind::LBrace), "'{'")?;
        let mut regs = Vec::new();
        let mut shared_decls = Vec::new();
        let mut const_decls = Vec::new();
        let mut local_decls = Vec::new();
        let mut statements = Vec::new();
        self.parse_block_body(
            &mut regs,
            &mut shared_decls,
            &mut const_decls,
            &mut local_decls,
            &mut statements,
        )?;

        Ok(Some(PtxFunc {
            name,
            visible,
            ret_params,
            in_params,
            regs,
            shared_decls,
            const_decls,
            local_decls,
            statements,
        }))
    }

    fn parse_kernel(&mut self, visible: bool) -> Result<PtxKernel, CompileError> {
        let name = self.expect_ident()?;
        self.expect_kind(|k| matches!(k, TokenKind::LParen), "'('")?;

        let mut params = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            if self.at_eof() {
                return self.err(self.peek().span, "unterminated kernel parameter list");
            }
            params.push(self.parse_param()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect_kind(|k| matches!(k, TokenKind::RParen), "')'")?;

        let mut reqntid = None;
        let mut maxntid = None;
        while !matches!(
            self.peek().kind,
            TokenKind::LBrace | TokenKind::Semicolon | TokenKind::Eof
        ) {
            match &self.peek().kind {
                TokenKind::Directive(d) if d == ".reqntid" => {
                    self.advance();
                    reqntid = Some(self.parse_ntid_triple()?);
                }
                TokenKind::Directive(d) if d == ".maxntid" => {
                    self.advance();
                    maxntid = Some(self.parse_ntid_triple()?);
                }
                TokenKind::Directive(d)
                    if matches!(d.as_str(), ".maxnreg" | ".minnctapersm" | ".maxnctapersm") =>
                {
                    self.advance();
                    let _ = self.expect_u32()?;
                }
                TokenKind::Directive(d) if d == ".blocksareclusters" => {
                    self.advance();
                }
                TokenKind::Directive(d) if d == ".cluster_dim" => {
                    self.advance();
                    let _ = self.parse_ntid_triple()?;
                }
                TokenKind::Directive(d) if d == ".pragma" => {
                    self.advance();
                    self.skip_until_semicolon();
                }
                TokenKind::Directive(d) if d == ".loc" => {
                    self.advance();
                    self.skip_loc_directive()?;
                }
                _ => {
                    self.advance();
                }
            }
        }
        if matches!(self.peek().kind, TokenKind::Semicolon) {
            self.advance();
            return Ok(PtxKernel {
                name,
                visible,
                params,
                reqntid,
                maxntid,
                regs: Vec::new(),
                shared_decls: Vec::new(),
                const_decls: Vec::new(),
                local_decls: Vec::new(),
                statements: Vec::new(),
            });
        }

        self.expect_kind(|k| matches!(k, TokenKind::LBrace), "'{'")?;

        let mut regs = Vec::new();
        let mut shared_decls = Vec::new();
        let mut const_decls = Vec::new();
        let mut local_decls = Vec::new();
        let mut statements = Vec::new();

        self.parse_block_body(
            &mut regs,
            &mut shared_decls,
            &mut const_decls,
            &mut local_decls,
            &mut statements,
        )?;

        Ok(PtxKernel {
            name,
            visible,
            params,
            reqntid,
            maxntid,
            regs,
            shared_decls,
            const_decls,
            local_decls,
            statements,
        })
    }

    fn resolve_scoped_reg(&self, name: &str) -> Option<String> {
        for scope in self.reg_scopes.iter().rev() {
            if let Some(mapped) = scope.get(name) {
                return Some(mapped.clone());
            }
        }
        None
    }

    fn bind_scoped_reg(&mut self, raw: &str, scope_id: Option<usize>) -> String {
        if let Some(sid) = scope_id {
            let clean = raw.trim_start_matches('%');
            let mapped = format!("%__s{sid}_{clean}");
            if let Some(top) = self.reg_scopes.last_mut() {
                top.insert(raw.to_owned(), mapped.clone());
            }
            mapped
        } else if raw.starts_with('%') {
            raw.to_owned()
        } else {
            let mapped = format!("%__r_{raw}");
            if let Some(top) = self.reg_scopes.last_mut() {
                top.insert(raw.to_owned(), mapped.clone());
            }
            mapped
        }
    }

    fn parse_block_body(
        &mut self,
        regs: &mut Vec<PtxRegDecl>,
        shared_decls: &mut Vec<PtxSharedDecl>,
        const_decls: &mut Vec<PtxConstDecl>,
        local_decls: &mut Vec<PtxLocalDecl>,
        statements: &mut Vec<PtxStatement>,
    ) -> Result<(), CompileError> {
        let scope_id = if self.reg_scopes.is_empty() {
            None
        } else {
            let sid = self.next_scope_id;
            self.next_scope_id += 1;
            Some(sid)
        };
        self.reg_scopes.push(HashMap::new());
        let res = self.parse_block_body_inner(
            scope_id,
            regs,
            shared_decls,
            const_decls,
            local_decls,
            statements,
        );
        self.reg_scopes.pop();
        res
    }

    fn parse_block_body_inner(
        &mut self,
        scope_id: Option<usize>,
        regs: &mut Vec<PtxRegDecl>,
        shared_decls: &mut Vec<PtxSharedDecl>,
        const_decls: &mut Vec<PtxConstDecl>,
        local_decls: &mut Vec<PtxLocalDecl>,
        statements: &mut Vec<PtxStatement>,
    ) -> Result<(), CompileError> {
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return self.err(self.peek().span, "unterminated kernel body '}'");
            }

            match &self.peek().kind {
                TokenKind::LBrace => {
                    self.advance();
                    self.parse_block_body(regs, shared_decls, const_decls, local_decls, statements)?;
                }
                TokenKind::Directive(d) => match d.as_str() {
                    ".reg" => {
                        self.advance();
                        regs.extend(self.parse_reg_decls(scope_id)?);
                    }
                    ".extern" => {
                        self.advance();
                        if matches!(&self.peek().kind, TokenKind::Directive(n) if n == ".shared") {
                            self.advance();
                            shared_decls.push(self.parse_shared_decl(true)?);
                        } else if matches!(&self.peek().kind, TokenKind::Directive(n) if n == ".const")
                        {
                            self.advance();
                            const_decls.push(self.parse_const_decl(true, false)?);
                        } else {
                            self.skip_until_semicolon();
                        }
                    }
                    ".shared" => {
                        self.advance();
                        shared_decls.push(self.parse_shared_decl(false)?);
                    }
                    ".const" => {
                        self.advance();
                        const_decls.push(self.parse_const_decl(false, false)?);
                    }
                    ".local" => {
                        self.advance();
                        local_decls.push(self.parse_local_decl()?);
                    }
                    ".param" => {
                        let tok = self.advance();
                        let p = self.parse_param_inner(tok.span)?;
                        if matches!(self.peek().kind, TokenKind::Semicolon) {
                            self.advance();
                        }
                        let total_bytes = p.ty.byte_size() * p.count.max(1);
                        let reg_ty = if p.count > 1 && p.ty.byte_size() == 1 {
                            match total_bytes {
                                8 => PtxType::B64,
                                4 => PtxType::B32,
                                2 => PtxType::B16,
                                _ => p.ty,
                            }
                        } else {
                            p.ty
                        };
                        let mapped_param = self.bind_scoped_reg(&p.name, scope_id);
                        regs.push(PtxRegDecl {
                            ty: reg_ty,
                            prefix: mapped_param,
                            count: None,
                        });
                    }
                    ".loc" => {
                        self.advance();
                        self.skip_loc_directive()?;
                    }
                    ".file" => {
                        self.advance();
                        self.skip_file_directive()?;
                    }
                    ".reqntid" | ".maxntid" => {
                        self.advance();
                        let _ = self.parse_ntid_triple()?;
                    }
                    ".minnctapersm" | ".maxnreg" | ".maxnctapersm" => {
                        self.advance();
                        let _ = self.expect_u32()?;
                        if matches!(self.peek().kind, TokenKind::Semicolon) {
                            self.advance();
                        }
                    }
                    ".blocksareclusters" => {
                        self.advance();
                        if matches!(self.peek().kind, TokenKind::Semicolon) {
                            self.advance();
                        }
                    }
                    ".cluster_dim" => {
                        self.advance();
                        let _ = self.parse_ntid_triple()?;
                        if matches!(self.peek().kind, TokenKind::Semicolon) {
                            self.advance();
                        }
                    }
                    _ => {
                        self.advance();
                        self.skip_until_semicolon();
                    }
                },
                TokenKind::Ident(label)
                    if matches!(self.peek_next().map(|t| &t.kind), Some(TokenKind::Colon)) =>
                {
                    let label = label.clone();
                    self.advance();
                    self.advance();
                    statements.push(PtxStatement::Label(label));
                }
                TokenKind::At | TokenKind::Ident(_) => {
                    let inst = self.parse_instruction()?;
                    statements.push(PtxStatement::Instruction(inst));
                }
                TokenKind::Semicolon => {
                    self.advance();
                }
                other => {
                    let span = self.peek().span;
                    return self.err(span, format!("unexpected token in kernel body: {other:?}"));
                }
            }
        }
        self.advance();
        Ok(())
    }

    fn parse_param(&mut self) -> Result<PtxParam, CompileError> {
        let dir = self.advance();
        match &dir.kind {
            TokenKind::Directive(d) if d == ".param" => {}
            _ => return self.err(dir.span, "expected '.param'"),
        }
        self.parse_param_inner(dir.span)
    }

    fn parse_param_or_reg_param(&mut self) -> Result<PtxParam, CompileError> {
        let dir = self.advance();
        match &dir.kind {
            TokenKind::Directive(d) if d == ".param" || d == ".reg" => {}
            _ => return self.err(dir.span, "expected '.param' or '.reg'"),
        }
        self.parse_param_inner(dir.span)
    }

    fn parse_param_inner(&mut self, span: Span) -> Result<PtxParam, CompileError> {
        let mut ty: Option<PtxType> = None;
        let mut align: Option<u32> = None;
        let mut is_ptr = false;
        let mut param_name: Option<String> = None;
        let mut count = 1u32;

        while !matches!(
            self.peek().kind,
            TokenKind::Comma | TokenKind::RParen | TokenKind::Semicolon | TokenKind::Eof
        ) {
            let tok = self.advance();
            match tok.kind {
                TokenKind::Directive(d) => {
                    let key = d.trim_start_matches('.');
                    if let Some(t) = PtxType::from_modifier(key) {
                        ty = Some(t);
                    } else if key == "ptr" {
                        is_ptr = true;
                    } else if key == "align" {
                        align = Some(self.expect_u32()?);
                    }
                }
                TokenKind::Ident(name) => {
                    param_name = Some(name);
                    if matches!(self.peek().kind, TokenKind::LBracket) {
                        self.advance();
                        count = self.expect_u32()?;
                        self.expect_kind(|k| matches!(k, TokenKind::RBracket), "']'")?;
                    }
                }
                TokenKind::Register(rname) => {
                    param_name = Some(rname);
                }
                _ => {
                    return self.err(tok.span, format!("unexpected token in param: {:?}", tok.kind));
                }
            }
        }

        let name = param_name.ok_or_else(|| CompileError::ParseError {
            line: span.line,
            col: span.col,
            message: "missing parameter name".to_owned(),
        })?;
        let ty = ty.unwrap_or(PtxType::U64);

        Ok(PtxParam {
            name,
            ty,
            count,
            align,
            is_ptr,
        })
    }

    fn parse_reg_decls(&mut self, scope_id: Option<usize>) -> Result<Vec<PtxRegDecl>, CompileError> {
        let mut ty: Option<PtxType> = None;
        while let TokenKind::Directive(d) = &self.peek().kind {
            let key = d.trim_start_matches('.');
            if let Some(t) = PtxType::from_modifier(key) {
                ty = Some(t);
                self.advance();
            } else {
                self.advance();
            }
        }
        let ty = ty.ok_or_else(|| CompileError::ParseError {
            line: self.peek().span.line,
            col: self.peek().span.col,
            message: "missing register type in .reg declaration".to_owned(),
        })?;

        let mut decls = Vec::new();
        loop {
            let reg_tok = self.advance();
            let raw_name = match reg_tok.kind {
                TokenKind::Register(r) | TokenKind::Ident(r) => r,
                _ => {
                    return self.err(
                        reg_tok.span,
                        format!("expected register name, got {:?}", reg_tok.kind),
                    )
                }
            };

            let count = if matches!(self.peek().kind, TokenKind::LAngle) {
                self.advance();
                let n = self.expect_u32()?;
                self.expect_kind(|k| matches!(k, TokenKind::RAngle), "'>'")?;
                Some(n)
            } else {
                None
            };

            let reg_name = match count {
                Some(n) if scope_id.is_some() || !raw_name.starts_with('%') => {
                    let prefix = self.bind_scoped_reg(&raw_name, scope_id);
                    if let Some(top) = self.reg_scopes.last_mut() {
                        for idx in 0..n {
                            top.insert(format!("{raw_name}{idx}"), format!("{prefix}{idx}"));
                        }
                    }
                    prefix
                }
                None if scope_id.is_some() || !raw_name.starts_with('%') => {
                    self.bind_scoped_reg(&raw_name, scope_id)
                }
                _ => raw_name,
            };

            decls.push(PtxRegDecl {
                ty,
                prefix: reg_name,
                count,
            });

            if matches!(self.peek().kind, TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }

        self.expect_kind(|k| matches!(k, TokenKind::Semicolon), "';'")?;
        Ok(decls)
    }

    fn parse_shared_decl(&mut self, is_extern: bool) -> Result<PtxSharedDecl, CompileError> {
        let mut ty: Option<PtxType> = None;
        let mut align = 4u32;

        while let TokenKind::Directive(d) = &self.peek().kind {
            let key = d.trim_start_matches('.').to_owned();
            self.advance();
            if key == "align" {
                align = self.expect_u32()?;
            } else if let Some(t) = PtxType::from_modifier(&key) {
                ty = Some(t);
            }
        }

        let name = self.expect_ident()?;
        let mut extern_arr = is_extern;
        let count = if matches!(self.peek().kind, TokenKind::LBracket) {
            self.advance();
            if matches!(self.peek().kind, TokenKind::RBracket) {
                self.advance();
                extern_arr = true;
                0
            } else {
                let n = self.expect_u32()?;
                self.expect_kind(|k| matches!(k, TokenKind::RBracket), "']'")?;
                n
            }
        } else {
            1
        };

        self.expect_kind(|k| matches!(k, TokenKind::Semicolon), "';'")?;

        Ok(PtxSharedDecl {
            name,
            ty: ty.unwrap_or(PtxType::B8),
            align,
            count,
            is_extern: extern_arr,
        })
    }

    fn parse_const_decl(
        &mut self,
        is_extern: bool,
        is_global: bool,
    ) -> Result<PtxConstDecl, CompileError> {
        let mut ty: Option<PtxType> = None;
        let mut align: Option<u32> = None;

        while let TokenKind::Directive(d) = &self.peek().kind {
            let key = d.trim_start_matches('.').to_owned();
            self.advance();
            if key == "align" {
                align = Some(self.expect_u32()?);
            } else if let Some(t) = PtxType::from_modifier(&key) {
                ty = Some(t);
            }
        }

        let elem_ty = ty.unwrap_or(PtxType::B8);
        let align = align.unwrap_or_else(|| elem_ty.byte_size().max(4));
        let name = self.expect_ident()?;
        let mut extern_arr = is_extern;
        let mut explicit_count: Option<u32> = None;

        if matches!(self.peek().kind, TokenKind::LBracket) {
            self.advance();
            if matches!(self.peek().kind, TokenKind::RBracket) {
                self.advance();
                explicit_count = Some(0);
            } else {
                let n = self.expect_u32()?;
                self.expect_kind(|k| matches!(k, TokenKind::RBracket), "']'")?;
                explicit_count = Some(n);
            }
        }

        let mut init_bytes = Vec::new();
        let mut parsed_elems = 0u32;
        if matches!(self.peek().kind, TokenKind::Equals) {
            self.advance();
            if matches!(self.peek().kind, TokenKind::LBrace) {
                self.advance();
                while !matches!(self.peek().kind, TokenKind::RBrace) {
                    if self.at_eof() {
                        return self.err(self.peek().span, "unterminated '.const' initializer");
                    }
                    self.parse_const_init_elem(elem_ty, &mut init_bytes)?;
                    parsed_elems += 1;
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect_kind(|k| matches!(k, TokenKind::RBrace), "'}'")?;
            } else {
                self.parse_const_init_elem(elem_ty, &mut init_bytes)?;
                parsed_elems = 1;
            }
        } else if explicit_count == Some(0) {
            extern_arr = true;
        }

        self.expect_kind(|k| matches!(k, TokenKind::Semicolon), "';'")?;

        let count = match explicit_count {
            Some(0) => parsed_elems,
            Some(n) => n,
            None => 1,
        };
        if !extern_arr {
            let total_bytes = (count.max(parsed_elems).max(1) * elem_ty.byte_size()) as usize;
            if init_bytes.len() < total_bytes {
                init_bytes.resize(total_bytes, 0);
            } else if init_bytes.len() > total_bytes {
                init_bytes.truncate(total_bytes);
            }
        }

        Ok(PtxConstDecl {
            name,
            ty: elem_ty,
            align,
            count: count.max(parsed_elems),
            init_bytes,
            is_extern: extern_arr,
            is_global,
        })
    }

    fn parse_const_init_elem(
        &mut self,
        elem_ty: PtxType,
        out: &mut Vec<u8>,
    ) -> Result<(), CompileError> {
        let sign = if matches!(self.peek().kind, TokenKind::Minus) {
            self.advance();
            -1i128
        } else if matches!(self.peek().kind, TokenKind::Plus) {
            self.advance();
            1i128
        } else {
            1i128
        };

        let tok = self.advance();
        match tok.kind {
            TokenKind::Int(u) => {
                let v = if sign < 0 {
                    -(u as i128)
                } else {
                    i128::from(u)
                };
                match elem_ty {
                    PtxType::Pred | PtxType::B8 | PtxType::U8 | PtxType::S8 => {
                        out.push(v as i8 as u8);
                    }
                    PtxType::B16 | PtxType::U16 | PtxType::S16 => {
                        out.extend_from_slice(&(v as i16 as u16).to_le_bytes());
                    }
                    PtxType::F16 => {
                        let bits = if sign < 0 {
                            encode_f16_bits(v as f32)
                        } else if u <= 0xFFFF {
                            u as u16
                        } else {
                            encode_f16_bits(v as f32)
                        };
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                    PtxType::Bf16 => {
                        let bits = if sign < 0 {
                            encode_bf16_bits(v as f32)
                        } else if u <= 0xFFFF {
                            u as u16
                        } else {
                            encode_bf16_bits(v as f32)
                        };
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                    PtxType::B32 | PtxType::U32 | PtxType::S32 | PtxType::F16x2 => {
                        out.extend_from_slice(&(v as i32 as u32).to_le_bytes());
                    }
                    PtxType::F32 => {
                        out.extend_from_slice(&(v as f32).to_bits().to_le_bytes());
                    }
                    PtxType::B64 | PtxType::U64 | PtxType::S64 => {
                        out.extend_from_slice(&(v as i64 as u64).to_le_bytes());
                    }
                    PtxType::F64 => {
                        out.extend_from_slice(&(v as f64).to_bits().to_le_bytes());
                    }
                }
                Ok(())
            }
            TokenKind::Float(mut f, raw) => {
                if sign < 0 {
                    f = -f;
                }
                let exact_f32_bits = if sign > 0 && (raw.starts_with("0f") || raw.starts_with("0F"))
                {
                    u32::from_str_radix(&raw[2..], 16).ok()
                } else {
                    None
                };
                let exact_f64_bits = if sign > 0 && (raw.starts_with("0d") || raw.starts_with("0D"))
                {
                    u64::from_str_radix(&raw[2..], 16).ok()
                } else {
                    None
                };
                match elem_ty {
                    PtxType::F16 => {
                        out.extend_from_slice(&encode_f16_bits(f as f32).to_le_bytes());
                    }
                    PtxType::Bf16 => {
                        out.extend_from_slice(&encode_bf16_bits(f as f32).to_le_bytes());
                    }
                    PtxType::F32 | PtxType::B32 | PtxType::U32 | PtxType::S32 | PtxType::F16x2 => {
                        let bits = exact_f32_bits.unwrap_or_else(|| (f as f32).to_bits());
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                    PtxType::F64 | PtxType::B64 | PtxType::U64 | PtxType::S64 => {
                        let bits = exact_f64_bits.unwrap_or_else(|| f.to_bits());
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                    PtxType::Pred | PtxType::B8 | PtxType::U8 | PtxType::S8 => {
                        out.push(f as i8 as u8);
                    }
                    PtxType::B16 | PtxType::U16 | PtxType::S16 => {
                        out.extend_from_slice(&(f as i16 as u16).to_le_bytes());
                    }
                }
                Ok(())
            }
            other => self.err(
                tok.span,
                format!("unexpected constant initializer token {other:?}"),
            ),
        }
    }

    fn parse_local_decl(&mut self) -> Result<PtxLocalDecl, CompileError> {
        let mut ty: Option<PtxType> = None;
        let mut align = 4u32;

        while let TokenKind::Directive(d) = &self.peek().kind {
            let key = d.trim_start_matches('.').to_owned();
            self.advance();
            if key == "align" {
                align = self.expect_u32()?;
            } else if let Some(t) = PtxType::from_modifier(&key) {
                ty = Some(t);
            }
        }

        let name = self.expect_ident()?;
        let count = if matches!(self.peek().kind, TokenKind::LBracket) {
            self.advance();
            let n = self.expect_u32()?;
            self.expect_kind(|k| matches!(k, TokenKind::RBracket), "']'")?;
            n
        } else {
            1
        };

        self.expect_kind(|k| matches!(k, TokenKind::Semicolon), "';'")?;

        Ok(PtxLocalDecl {
            name,
            ty: ty.unwrap_or(PtxType::B8),
            align,
            count,
        })
    }

    fn parse_instruction(&mut self) -> Result<PtxInstruction, CompileError> {
        let pred = if matches!(self.peek().kind, TokenKind::At) {
            self.advance();
            let negated = if matches!(self.peek().kind, TokenKind::Bang) {
                self.advance();
                true
            } else {
                false
            };
            let rtok = self.advance();
            let reg = match rtok.kind {
                TokenKind::Register(r) => self.resolve_scoped_reg(&r).unwrap_or(r),
                TokenKind::Ident(s) => match self.resolve_scoped_reg(&s) {
                    Some(mapped) => mapped,
                    None => return self.err(rtok.span, "expected predicate register after '@'"),
                },
                _ => return self.err(rtok.span, "expected predicate register after '@'"),
            };
            Some(PtxPredicate { reg, negated })
        } else {
            None
        };

        let op_tok = self.advance();
        let full_op = match op_tok.kind {
            TokenKind::Ident(s) => s,
            _ => {
                return self.err(
                    op_tok.span,
                    format!("expected opcode, got {:?}", op_tok.kind),
                )
            }
        };

        let mut parts = full_op.split('.');
        let opcode = parts.next().unwrap_or("").to_owned();
        let modifiers: Vec<String> = parts.map(|p| p.to_owned()).collect();

        let mut operands = Vec::new();
        while !matches!(self.peek().kind, TokenKind::Semicolon | TokenKind::Eof) {
            operands.push(self.parse_operand()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }

        self.expect_kind(|k| matches!(k, TokenKind::Semicolon), "';'")?;

        Ok(PtxInstruction {
            pred,
            opcode,
            modifiers,
            operands,
        })
    }

    fn parse_reg_or_pipe_tuple(&mut self, first_reg: String) -> Result<PtxOperand, CompileError> {
        let first_op = if first_reg == "_" {
            PtxOperand::Ident("_".to_owned())
        } else {
            PtxOperand::Reg(first_reg.clone())
        };
        if matches!(self.peek().kind, TokenKind::Pipe) {
            let mut items = vec![first_op];
            while matches!(self.peek().kind, TokenKind::Pipe) {
                self.advance();
                let next_tok = self.advance();
                match next_tok.kind {
                    TokenKind::Register(r2) => {
                        let mapped = self.resolve_scoped_reg(&r2).unwrap_or(r2);
                        items.push(PtxOperand::Reg(mapped));
                    }
                    TokenKind::Ident(s) => {
                        if let Some(mapped) = self.resolve_scoped_reg(&s) {
                            items.push(PtxOperand::Reg(mapped));
                        } else {
                            items.push(PtxOperand::Ident(s));
                        }
                    }
                    _ => {
                        return self.err(
                            next_tok.span,
                            "expected register after '|' in tuple operand",
                        )
                    }
                }
            }
            Ok(PtxOperand::Tuple(items))
        } else {
            Ok(PtxOperand::Reg(first_reg))
        }
    }

    fn parse_operand(&mut self) -> Result<PtxOperand, CompileError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Register(r) => {
                let mapped = self.resolve_scoped_reg(&r).unwrap_or(r);
                self.parse_reg_or_pipe_tuple(mapped)
            }
            TokenKind::Bang => {
                let next_tok = self.advance();
                match next_tok.kind {
                    TokenKind::Register(r) => {
                        let mapped = self.resolve_scoped_reg(&r).unwrap_or(r);
                        Ok(PtxOperand::NegatedReg(mapped))
                    }
                    TokenKind::Ident(s) => match self.resolve_scoped_reg(&s) {
                        Some(mapped) => Ok(PtxOperand::NegatedReg(mapped)),
                        None => self.err(next_tok.span, "expected register after '!'"),
                    },
                    _ => self.err(next_tok.span, "expected register after '!'"),
                }
            }
            TokenKind::Ident(s) | TokenKind::Directive(s) => {
                if let Some(mapped) = self.resolve_scoped_reg(&s) {
                    return self.parse_reg_or_pipe_tuple(mapped);
                }
                if s == "_" && matches!(self.peek().kind, TokenKind::Pipe) {
                    return self.parse_reg_or_pipe_tuple(s);
                }
                if matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) {
                    let mut sign = 1i64;
                    while matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) {
                        if matches!(self.advance().kind, TokenKind::Minus) {
                            sign = -sign;
                        }
                    }
                    let off_tok = self.advance();
                    match off_tok.kind {
                        TokenKind::Int(v) => {
                            let iv = i64::try_from(v).map_err(|_| CompileError::ParseError {
                                line: off_tok.span.line,
                                col: off_tok.span.col,
                                message: "symbol offset overflow".to_owned(),
                            })?;
                            Ok(PtxOperand::SymbolOffset {
                                sym: s,
                                offset: sign * iv,
                            })
                        }
                        _ => self.err(off_tok.span, "expected integer offset after symbol +/-"),
                    }
                } else {
                    Ok(PtxOperand::Ident(s))
                }
            }
            TokenKind::Int(v) => Ok(PtxOperand::ImmInt(i128::from(v))),
            TokenKind::Float(v, _) => Ok(PtxOperand::ImmFloat(v)),
            TokenKind::Minus => {
                let next = self.advance();
                match next.kind {
                    TokenKind::Int(v) => Ok(PtxOperand::ImmInt(-i128::from(v))),
                    TokenKind::Float(v, _) => Ok(PtxOperand::ImmFloat(-v)),
                    _ => self.err(next.span, "expected number after '-'"),
                }
            }
            TokenKind::LBracket => {
                let base_tok = self.advance();
                let raw_base = match base_tok.kind {
                    TokenKind::Register(r) | TokenKind::Ident(r) => r,
                    _ => {
                        return self.err(
                            base_tok.span,
                            "expected register or symbol inside '[...]'",
                        )
                    }
                };
                let base = self.resolve_scoped_reg(&raw_base).unwrap_or(raw_base);
                let mut offset = 0i64;
                if matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) {
                    let mut sign = 1i64;
                    while matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) {
                        if matches!(self.advance().kind, TokenKind::Minus) {
                            sign = -sign;
                        }
                    }
                    let off_tok = self.advance();
                    match off_tok.kind {
                        TokenKind::Int(v) => {
                            let iv = i64::try_from(v).map_err(|_| CompileError::ParseError {
                                line: off_tok.span.line,
                                col: off_tok.span.col,
                                message: "memory offset overflow".to_owned(),
                            })?;
                            offset = sign * iv;
                        }
                        _ => return self.err(off_tok.span, "expected integer memory offset"),
                    }
                }
                self.expect_kind(|k| matches!(k, TokenKind::RBracket), "']'")?;
                Ok(PtxOperand::Mem { base, offset })
            }
            TokenKind::LBrace => {
                let mut items = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RBrace) {
                    if self.at_eof() {
                        return self.err(self.peek().span, "unterminated '{...}' operand");
                    }
                    items.push(self.parse_operand()?);
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect_kind(|k| matches!(k, TokenKind::RBrace), "'}'")?;
                Ok(PtxOperand::Tuple(items))
            }
            TokenKind::LParen => {
                let mut items = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RParen) {
                    if self.at_eof() {
                        return self.err(self.peek().span, "unterminated '(...)' operand");
                    }
                    items.push(self.parse_operand()?);
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect_kind(|k| matches!(k, TokenKind::RParen), "')'")?;
                Ok(PtxOperand::Tuple(items))
            }
            other => self.err(tok.span, format!("unexpected operand token {other:?}")),
        }
    }
}

fn encode_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let base_m = (mant >> 13) as u16;
    let combined = ((new_exp as u16) << 10) | base_m;
    sign | combined.wrapping_add(round_bit as u16)
}

fn encode_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    (bits.wrapping_add(bias) >> 16) as u16
}

fn is_ptx_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'%')
}

/// Fast single-pass `< 0.5 ms` byte scanner indexing every top-level `.entry <name>` span
/// `(entry_name, prefix_byte_start, entry_byte_end)` without lexing or building an AST for
/// multi-megabyte template PTX blobs.
pub fn scan_ptx_entries_fast(src: &str) -> Vec<(String, usize, usize)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut entries = Vec::new();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut qual_start: Option<usize> = None;

    let skip_ws_and_comments = |mut p: usize| -> usize {
        while p < len {
            let b = bytes[p];
            if b.is_ascii_whitespace() {
                p += 1;
            } else if b == b'/' && p + 1 < len && bytes[p + 1] == b'/' {
                p += 2;
                while p < len && bytes[p] != b'\n' {
                    p += 1;
                }
            } else if b == b'/' && p + 1 < len && bytes[p + 1] == b'*' {
                p += 2;
                while p + 1 < len && !(bytes[p] == b'*' && bytes[p + 1] == b'/') {
                    p += 1;
                }
                p = (p + 2).min(len);
            } else {
                break;
            }
        }
        p
    };

    while i < len {
        i = skip_ws_and_comments(i);
        if i >= len {
            break;
        }
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'{' {
            brace_depth += 1;
            qual_start = None;
            i += 1;
            continue;
        }
        if b == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            qual_start = None;
            i += 1;
            continue;
        }
        if b == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if b == b';' {
            if brace_depth == 0 && paren_depth == 0 {
                qual_start = None;
            }
            i += 1;
            continue;
        }

        if brace_depth == 0 && paren_depth == 0 && b == b'.' {
            let dir_start = i;
            i += 1;
            while i < len && is_ptx_word_byte(bytes[i]) {
                i += 1;
            }
            let dir = &src[dir_start..i];
            match dir {
                ".visible" | ".extern" | ".weak" | ".common" => {
                    if qual_start.is_none() {
                        qual_start = Some(dir_start);
                    }
                }
                ".entry" => {
                    let span_start = qual_start.take().unwrap_or(dir_start);
                    i = skip_ws_and_comments(i);
                    let name_start = i;
                    while i < len && is_ptx_word_byte(bytes[i]) {
                        i += 1;
                    }
                    if i == name_start {
                        continue;
                    }
                    let name = src[name_start..i].to_owned();
                    // Scan forward to matching top-level `{ ... }` body end (or `;` prototype).
                    let mut ed_brace = 0usize;
                    let mut ed_paren = 0usize;
                    let mut saw_body = false;
                    while i < len {
                        i = skip_ws_and_comments(i);
                        if i >= len {
                            break;
                        }
                        let c = bytes[i];
                        if c == b'"' {
                            i += 1;
                            while i < len {
                                if bytes[i] == b'\\' {
                                    i = (i + 2).min(len);
                                } else if bytes[i] == b'"' {
                                    i += 1;
                                    break;
                                } else {
                                    i += 1;
                                }
                            }
                        } else if c == b'(' {
                            ed_paren += 1;
                            i += 1;
                        } else if c == b')' {
                            ed_paren = ed_paren.saturating_sub(1);
                            i += 1;
                        } else if c == b'{' {
                            ed_brace += 1;
                            saw_body = true;
                            i += 1;
                        } else if c == b'}' {
                            ed_brace = ed_brace.saturating_sub(1);
                            i += 1;
                            if saw_body && ed_brace == 0 {
                                let after_ws = skip_ws_and_comments(i);
                                if after_ws < len && bytes[after_ws] == b';' {
                                    i = after_ws + 1;
                                }
                                break;
                            }
                        } else if c == b';' && !saw_body && ed_brace == 0 && ed_paren == 0 {
                            i += 1;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                    entries.push((name, span_start, i));
                }
                _ => {
                    qual_start = None;
                }
            }
            continue;
        }

        if brace_depth == 0 && paren_depth == 0 {
            qual_start = None;
        }
        if is_ptx_word_byte(b) || b == b'.' {
            i += 1;
            while i < len && (is_ptx_word_byte(bytes[i]) || bytes[i] == b'.') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    entries
}

/// Extracts a self-contained PTX source string retaining all module headers, global `.shared`/`.const`
/// declarations, and `.func` helpers while stripping all `.entry` kernels other than `target_name`.
pub fn slice_ptx_for_single_entry(
    src: &str,
    entries: &[(String, usize, usize)],
    target_name: &str,
) -> Option<String> {
    if !entries.iter().any(|(n, _, _)| n == target_name) {
        return None;
    }
    let mut stripped_bytes = 0usize;
    for (n, s, e) in entries {
        if n != target_name && e > s {
            stripped_bytes = stripped_bytes.saturating_add(e - s);
        }
    }
    let mut out = String::with_capacity(src.len().saturating_sub(stripped_bytes) + 64);
    let mut cursor = 0usize;
    for (n, s, e) in entries {
        if n == target_name || *s < cursor || *e > src.len() || *e <= *s {
            continue;
        }
        out.push_str(&src[cursor..*s]);
        out.push('\n');
        cursor = *e;
    }
    out.push_str(&src[cursor..]);
    Some(out)
}
