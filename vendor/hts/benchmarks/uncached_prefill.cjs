'use strict';

const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const https = require('node:https');

function saltedRequest(body) {
  return JSON.stringify({ ...JSON.parse(body), cache_salt: crypto.randomUUID() });
}

function metric(text, name) {
  const rows = text.split('\n').filter(line => line.startsWith(`vllm:${name}{`));
  const value = Number(rows[0]?.trim().split(/\s+/).at(-1));
  if (rows.length !== 1 || !Number.isFinite(value) || value < 0) {
    throw Error(`Missing or invalid counter ${name}`);
  }
  return value;
}

function verifyWindow(before, after, count) {
  function delta(name) {
    const change = metric(after, name) - metric(before, name);
    if (change < 0) throw Error(`Counter reset: ${name}`);
    return change;
  }

  const queries = delta('prefix_cache_queries_total');
  const hits = delta('prefix_cache_hits_total');
  const requests = delta('request_prefill_time_seconds_count');
  if (!Number.isSafeInteger(queries) || queries <= 0 || hits !== 0 || requests !== count) {
    throw Error(`Uncached prefill check failed: ${queries} queried, ${hits} hits, ${requests} requests`);
  }
  return { queried_tokens: queries, hit_tokens: hits, requests };
}

function startProxy(key, salt, upstreamUrl, port) {
  const target = new URL(upstreamUrl);
  if (!['http:', 'https:'].includes(target.protocol)) throw Error('Unsupported upstream protocol');
  const transport = target.protocol === 'https:' ? https : http;
  return http.createServer(async (request, response) => {
    try {
      const headers = { ...request.headers, authorization: `Bearer ${key}` };
      let body;
      if (salt && request.method === 'POST' && request.url === '/v1/chat/completions') {
        request.setEncoding('utf8');
        let source = '';
        for await (const chunk of request) source += chunk;
        body = saltedRequest(source);
        delete headers['transfer-encoding'];
        headers['content-length'] = Buffer.byteLength(body);
      }
      const upstream = transport.request(target, {
        path: request.url, method: request.method, headers: { ...headers, host: target.host },
      }, reply => {
        response.writeHead(reply.statusCode, reply.headers);
        reply.pipe(response);
      });
      upstream.on('error', () => {
        if (!response.headersSent) response.writeHead(502);
        response.end();
      });
      if (body === undefined) request.pipe(upstream);
      else upstream.end(body);
    } catch {
      if (!response.headersSent) response.writeHead(400);
      response.end();
    }
  }).listen(port, '127.0.0.1');
}

if (require.main === module) {
  const [action, ...args] = process.argv.slice(2);
  if (action === 'proxy' && process.env.HY4_PROXY_KEY) {
    startProxy(process.env.HY4_PROXY_KEY, args[0].startsWith('prefill-'),
      process.env.HY4_PROXY_UPSTREAM || 'http://127.0.0.1:18209',
      Number(process.env.HY4_PROXY_PORT || 18977));
  } else if (action === 'verify') {
    const [before, after, count] = args;
    console.log(JSON.stringify(verifyWindow(fs.readFileSync(before, 'utf8'),
      fs.readFileSync(after, 'utf8'), Number(count))));
  } else {
    throw Error('Expected proxy or verify');
  }
}

module.exports = { saltedRequest, verifyWindow };
