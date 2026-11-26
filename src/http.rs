//! Just enough HTTP/1.1 to GET a few endpoints from an inference server on
//! the local network. No TLS.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(3);
const MAX_BODY: u64 = 8 * 1024 * 1024;

pub struct Endpoint {
    host: String,
    port: u16,
    base: String,
    pub url: String,
}

impl Endpoint {
    pub fn parse(url: &str) -> Result<Self, String> {
        if url.starts_with("https://") {
            return Err("https isn't supported yet; use http:// (or an ssh tunnel)".into());
        }
        let rest = url.strip_prefix("http://").unwrap_or(url);
        let (authority, base) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
        let (host, port) = match authority.rsplit_once(':') {
            // "[::1]:8080" splits fine; a bare "::1" doesn't have a port.
            Some((h, p)) if !h.is_empty() && (!h.contains(':') || h.ends_with(']')) => {
                (h, p.parse().map_err(|_| format!("bad port in {url}"))?)
            }
            _ => (authority, 80),
        };
        if host.is_empty() {
            return Err(format!("no host in {url}"));
        }
        Ok(Self {
            host: host.trim_start_matches('[').trim_end_matches(']').to_string(),
            port,
            base: base.trim_end_matches('/').to_string(),
            url: format!("http://{authority}{base}"),
        })
    }

    /// Returns the status code and body.
    pub fn get(&self, path: &str, key: Option<&str>) -> Result<(u16, String), String> {
        let addr = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or_else(|| format!("can't resolve {}", self.host))?;
        let mut stream = TcpStream::connect_timeout(&addr, TIMEOUT).map_err(|e| e.to_string())?;
        stream.set_read_timeout(Some(TIMEOUT)).map_err(|e| e.to_string())?;
        stream.set_write_timeout(Some(TIMEOUT)).map_err(|e| e.to_string())?;

        let host = if self.host.contains(':') { format!("[{}]", self.host) } else { self.host.clone() };
        let mut req = format!(
            "GET {}{path} HTTP/1.1\r\nHost: {host}:{}\r\nUser-Agent: llmtop\r\nAccept: */*\r\nConnection: close\r\n",
            self.base, self.port
        );
        if let Some(key) = key {
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;

        let mut raw = Vec::new();
        stream.take(MAX_BODY).read_to_end(&mut raw).map_err(|e| e.to_string())?;
        parse_response(&raw)
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_response(raw: &[u8]) -> Result<(u16, String), String> {
    let split = find(raw, b"\r\n\r\n").ok_or("incomplete HTTP response")?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .ok_or("bad HTTP status line")?;
    let chunked = head.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let body = &raw[split + 4..];
    let body = if chunked { dechunk(body) } else { body.to_vec() };
    Ok((status, String::from_utf8_lossy(&body).into_owned()))
}

fn dechunk(mut rest: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(eol) = find(rest, b"\r\n") {
        let size = String::from_utf8_lossy(&rest[..eol]);
        let size = usize::from_str_radix(size.split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
        if size == 0 {
            break;
        }
        let start = eol + 2;
        let end = (start + size).min(rest.len());
        out.extend_from_slice(&rest[start..end]);
        rest = rest.get(end + 2..).unwrap_or(&[]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_urls() {
        let e = Endpoint::parse("http://10.0.0.5:8080/").unwrap();
        assert_eq!((e.host.as_str(), e.port, e.base.as_str()), ("10.0.0.5", 8080, ""));
        let e = Endpoint::parse("gpu-box:9000/llama").unwrap();
        assert_eq!((e.host.as_str(), e.port, e.base.as_str()), ("gpu-box", 9000, "/llama"));
        let e = Endpoint::parse("http://[::1]:8080").unwrap();
        assert_eq!((e.host.as_str(), e.port), ("::1", 8080));
        assert!(Endpoint::parse("https://x").is_err());
    }

    #[test]
    fn reads_plain_and_chunked_bodies() {
        let plain = b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n{\"a\":1}";
        assert_eq!(parse_response(plain).unwrap(), (200, "{\"a\":1}".into()));
        let chunked = b"HTTP/1.1 401 Unauthorized\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nnope\r\n3\r\n!!!\r\n0\r\n\r\n";
        assert_eq!(parse_response(chunked).unwrap(), (401, "nope!!!".into()));
    }
}
