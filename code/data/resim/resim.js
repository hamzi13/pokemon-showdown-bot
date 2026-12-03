'use strict';

const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const sim = require(path.resolve(__dirname, '../../../../pokemon-showdown/dist/sim'));
const { extractChannelMessages } = require(path.resolve(__dirname, '../../../../pokemon-showdown/dist/sim/battle'));

const DATA_DIR = path.resolve(__dirname, '..');
const RAW_DIR = path.join(DATA_DIR, 'raw');
const RAW_INDEX = path.join(RAW_DIR, '_index.csv');
const PROCESSED_DIR = path.join(DATA_DIR, 'processed');
const SIM_OUT_DIR = path.join(PROCESSED_DIR, 'sim');
const SIM_INDEX = path.join(PROCESSED_DIR, 'sim_index.csv');
const SIM_INDEX_BACKUP = path.join(PROCESSED_DIR, 'sim_index.backup.csv');
const MAIN_SERVER_PREFIX = 'gen9randombattle-';
const EMPTY_PLAYER_RE = /^\|player\|p[12]\|$/;

const SIM_INDEX_HEADER = [
  'id',
  'ok',
  'reason',
  'turns',
  'n_dec_p1',
  'n_dec_p2',
  'rating_p1',
  'rating_p2',
  'winner',
  'forfeit',
  'first_diff',
].join(',');

const DROP_PREFIXES = [
  '|t:|',
  '|j|',
  '|J|',
  '|l|',
  '|L|',
  '|c|',
  '|c:|',
  '|raw|',
  '|html|',
  '|uhtml|',
  '|uhtmlchange|',
  '|error|',
  '|hidelines|',
  '|badge|',
  '|inactive|',
  '|inactiveoff|',
  '|n|',
  '|N|',
  '|chat|',
  '|timestamp|',
];

const seenUnknownCommands = new Set();

function parseCsvLine(line) {
  const fields = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ',') {
        fields.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
  }
  fields.push(cur);
  return fields;
}

function csvEscape(val) {
  if (val === null || val === undefined) return '';
  const s = String(val);
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function readCsvIds(csvPath) {
  const ids = [];
  if (!fs.existsSync(csvPath)) return ids;
  const content = fs.readFileSync(csvPath, 'utf8');
  const lines = content.split(/\r?\n/);
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    const cols = parseCsvLine(line);
    if (cols[0]) ids.push(cols[0]);
  }
  return ids;
}

function isMainServerId(id) {
  return typeof id === 'string' && id.startsWith(MAIN_SERVER_PREFIX);
}

function normalizeLogLines(lines) {
  const out = [];
  let started = false;
  for (const rawLine of lines) {
    const line = rawLine.replace(/\r$/, '');
    if (line === '' || line === '|') continue;
    if (!line.startsWith('|')) continue;
    if (EMPTY_PLAYER_RE.test(line)) continue;
    if (
      line.startsWith('|-message|') &&
      (line.endsWith(' forfeited.') || line.endsWith(' lost due to inactivity.'))
    ) {
      continue;
    }
    let drop = false;
    for (let i = 0; i < DROP_PREFIXES.length; i++) {
      if (line.startsWith(DROP_PREFIXES[i])) {
        drop = true;
        break;
      }
    }
    if (drop) continue;
    if (line === '|start') {
      started = true;
    } else if (started && line.startsWith('|player|')) {
      // Room-level mid-battle disconnect/reconnect lines are not part of sim.Battle.
      continue;
    }
    out.push(line);
  }
  return out;
}

function sliceUpToLastTurn(lines) {
  let lastTurnIdx = -1;
  for (let i = lines.length - 1; i >= 0; i--) {
    if (lines[i].startsWith('|turn|')) {
      lastTurnIdx = i;
      break;
    }
  }
  return lastTurnIdx === -1 ? lines : lines.slice(0, lastTurnIdx + 1);
}

function parsePlayerMetaFromLog(logStr) {
  const ratings = { p1: null, p2: null };
  const names = { p1: '', p2: '' };
  if (!logStr) return { ratings, names };
  for (const rawLine of logStr.split(/\r?\n/)) {
    if (!rawLine.startsWith('|player|')) continue;
    const parts = rawLine.split('|');
    const slot = parts[2];
    if (slot !== 'p1' && slot !== 'p2') continue;
    if (!names[slot] && parts[3]) names[slot] = parts[3];
    if (ratings[slot] === null && parts[5] !== undefined && parts[5] !== '') {
      const n = Number(parts[5]);
      if (Number.isFinite(n)) ratings[slot] = n;
    }
    if (names.p1 && names.p2 && ratings.p1 !== null && ratings.p2 !== null) break;
  }
  return { ratings, names };
}

function flushPlayerLog(battle, pN, channelId, lastIndex, streams) {
  if (lastIndex[pN] >= battle.log.length) return;
  const chunk = battle.log.slice(lastIndex[pN]).join('\n');
  const extracted = extractChannelMessages(chunk, [channelId])[channelId];
  if (extracted && extracted.length) {
    for (let i = 0; i < extracted.length; i++) {
      streams[pN].push(extracted[i]);
    }
  }
  lastIndex[pN] = battle.log.length;
}

function resolveWinnerSide(battle) {
  if (!battle || !battle.winner) return '';
  if (battle.p1 && battle.winner === battle.p1.name) return 'p1';
  if (battle.p2 && battle.winner === battle.p2.name) return 'p2';
  return battle.winner;
}

function resimulateReplay(id) {
  const rawPath = path.join(RAW_DIR, `${id}.json`);
  const replay = JSON.parse(fs.readFileSync(rawPath, 'utf8'));
  const { ratings, names: logNames } = parsePlayerMetaFromLog(replay.log || '');

  const makeFailure = (reason, battle, decisions, forfeit, firstDiff = '') => ({
    row: {
      id,
      ok: false,
      reason,
      turns: battle ? battle.turn : 0,
      n_dec_p1: decisions.p1.length,
      n_dec_p2: decisions.p2.length,
      rating_p1: ratings.p1,
      rating_p2: ratings.p2,
      winner: resolveWinnerSide(battle),
      forfeit,
      first_diff: firstDiff,
    },
    output: null,
  });

  if (!replay.inputlog || !replay.inputlog.trim()) {
    return makeFailure('missing_inputlog', null, { p1: [], p2: [] }, false);
  }

  let battle = null;
  let forfeit = false;
  const lastIndex = { p1: 0, p2: 0 };
  const streams = { p1: [], p2: [] };
  const decisions = { p1: [], p2: [] };
  const channelMap = { p1: 1, p2: 2 };

  const inputLines = replay.inputlog.split(/\r?\n/);

  for (const rawLine of inputLines) {
    const line = rawLine.trim();
    if (!line || !line.startsWith('>')) continue;

    const spaceIdx = line.indexOf(' ');
    const cmd = spaceIdx === -1 ? line.slice(1) : line.slice(1, spaceIdx);
    const rest = spaceIdx === -1 ? '' : line.slice(spaceIdx + 1);

    if (cmd === 'version' || cmd === 'version-origin') {
      continue;
    }

    if (cmd === 'start') {
      const startJson = JSON.parse(rest);
      const startOpts = {
        formatid: startJson.formatid,
        seed: startJson.seed,
      };
      if (startJson.rated !== undefined) {
        startOpts.rated = startJson.rated;
      }
      battle = new sim.Battle(startOpts);
      continue;
    }

    if (!battle) {
      return makeFailure(`command_before_start:${cmd}`, battle, decisions, forfeit);
    }

    if (cmd === 'player') {
      const slotSpace = rest.indexOf(' ');
      if (slotSpace === -1) continue;
      const slot = rest.slice(0, slotSpace);
      const playerJson = JSON.parse(rest.slice(slotSpace + 1));
      battle.setPlayer(slot, playerJson);
      continue;
    }

    if (cmd === 'p1' || cmd === 'p2') {
      const pN = cmd;
      const choice = rest;
      const side = battle[pN];
      const request = side && side.activeRequest;

      if (request && !request.wait) {
        flushPlayerLog(battle, pN, channelMap[pN], lastIndex, streams);
        streams[pN].push('|request|' + JSON.stringify(request));
        const streamIndex = streams[pN].length - 1;
        decisions[pN].push({
          turn: battle.turn,
          stream_index: streamIndex,
          choice,
          forced: !!request.forceSwitch,
        });
      }

      let chosen;
      try {
        chosen = battle.choose(pN, choice);
      } catch (err) {
        return makeFailure('invalid_choice', battle, decisions, forfeit);
      }
      if (!chosen) {
        return makeFailure('invalid_choice', battle, decisions, forfeit);
      }
      continue;
    }

    if (cmd === 'forcelose') {
      forfeit = true;
      battle.lose(rest.trim());
      continue;
    }

    if (!seenUnknownCommands.has(cmd)) {
      seenUnknownCommands.add(cmd);
      console.warn(`Skipping unknown inputlog command ">${cmd}" (logged once)`);
    }
  }

  if (!battle) {
    return makeFailure('no_battle_started', battle, decisions, forfeit);
  }

  // Append remaining log lines to both streams
  flushPlayerLog(battle, 'p1', 1, lastIndex, streams);
  flushPlayerLog(battle, 'p2', 2, lastIndex, streams);

  // Validation: compare normalized original log vs omniscient (-1) up to and including last |turn|
  const origNorm = sliceUpToLastTurn(normalizeLogLines((replay.log || '').split(/\r?\n/)));
  const simOmniscient = extractChannelMessages(battle.log.join('\n'), [-1])[-1] || [];
  const simNorm = sliceUpToLastTurn(normalizeLogLines(simOmniscient));

  const maxLen = Math.max(origNorm.length, simNorm.length);
  let firstDiff = '';
  for (let i = 0; i < maxLen; i++) {
    const o = i < origNorm.length ? origNorm[i] : '<EOF>';
    const s = i < simNorm.length ? simNorm[i] : '<EOF>';
    if (o !== s) {
      firstDiff = `line ${i}: orig=${o} || sim=${s}`;
      break;
    }
  }

  if (firstDiff) {
    return makeFailure('log_mismatch', battle, decisions, forfeit, firstDiff);
  }

  const p1Name = logNames.p1 || (battle.p1 && battle.p1.name) || (replay.players && replay.players[0]) || '';
  const p2Name = logNames.p2 || (battle.p2 && battle.p2.name) || (replay.players && replay.players[1]) || '';
  const winner = resolveWinnerSide(battle);

  const output = {
    id,
    ok: true,
    players: {
      p1: {
        name: p1Name,
        rating: ratings.p1,
        stream: streams.p1,
        decisions: decisions.p1,
      },
      p2: {
        name: p2Name,
        rating: ratings.p2,
        stream: streams.p2,
        decisions: decisions.p2,
      },
    },
    winner,
    forfeit,
  };

  return {
    row: {
      id,
      ok: true,
      reason: '',
      turns: battle.turn,
      n_dec_p1: decisions.p1.length,
      n_dec_p2: decisions.p2.length,
      rating_p1: ratings.p1,
      rating_p2: ratings.p2,
      winner,
      forfeit,
      first_diff: '',
    },
    output,
  };
}

function formatSummary(processed, okCount, reasonCounts, elapsedMs) {
  const pct = processed > 0 ? ((okCount / processed) * 100).toFixed(1) : '0.0';
  const failParts = Object.entries(reasonCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k}=${v}`);
  const failStr = failParts.length ? failParts.join(', ') : 'none';
  const secs = (elapsedMs / 1000).toFixed(1);
  return `Processed: ${processed} | OK: ${okCount} (${pct}%) | Failures: ${failStr} | ${secs}s`;
}

function rowToCsv(row) {
  return [
    row.id,
    row.ok,
    row.reason,
    row.turns,
    row.n_dec_p1,
    row.n_dec_p2,
    row.rating_p1 === null ? '' : row.rating_p1,
    row.rating_p2 === null ? '' : row.rating_p2,
    row.winner,
    row.forfeit,
    row.first_diff,
  ]
    .map(csvEscape)
    .join(',');
}

function prepareRetryFailed() {
  if (!fs.existsSync(SIM_INDEX)) return;
  fs.copyFileSync(SIM_INDEX, SIM_INDEX_BACKUP);
  const content = fs.readFileSync(SIM_INDEX, 'utf8');
  const lines = content.split(/\r?\n/);
  const header = lines.length > 0 && lines[0] ? lines[0] : SIM_INDEX_HEADER;
  const kept = [header];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    const cols = parseCsvLine(line);
    if (isMainServerId(cols[0]) && cols[1] === 'true') {
      kept.push(line);
    }
  }
  fs.writeFileSync(SIM_INDEX, kept.join('\n') + '\n', 'utf8');
}

function printOverallSummary(csvPath) {
  let mainTotal = 0;
  let mainOk = 0;
  let highRatedTotal = 0;
  let highRatedOk = 0;

  if (fs.existsSync(csvPath)) {
    const content = fs.readFileSync(csvPath, 'utf8');
    const lines = content.split(/\r?\n/);
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i];
      if (!line) continue;
      const cols = parseCsvLine(line);
      if (!isMainServerId(cols[0])) continue;
      const isOk = cols[1] === 'true';
      mainTotal++;
      if (isOk) mainOk++;

      for (const ratingStr of [cols[6], cols[7]]) {
        if (ratingStr !== undefined && ratingStr !== '') {
          const rating = Number(ratingStr);
          if (Number.isFinite(rating) && rating >= 1500) {
            highRatedTotal++;
            if (isOk) highRatedOk++;
          }
        }
      }
    }
  }

  const mainPct = mainTotal > 0 ? ((mainOk / mainTotal) * 100).toFixed(1) : '0.0';
  const highRatedPct = highRatedTotal > 0 ? ((highRatedOk / highRatedTotal) * 100).toFixed(1) : '0.0';
  console.log(`Main-server OK: ${mainOk} / ${mainTotal} (${mainPct}%)`);
  console.log(`Player-sides rated >=1500 OK: ${highRatedOk} / ${highRatedTotal} (${highRatedPct}%)`);
}

function main() {
  let retryFailed = false;
  let maxReplays = Infinity;
  for (const arg of process.argv.slice(2)) {
    if (arg === '--retry-failed') {
      retryFailed = true;
    } else {
      const parsed = Number(arg);
      if (!Number.isInteger(parsed) || parsed < 0) {
        console.error(`Invalid argument: "${arg}". Expected a non-negative integer or --retry-failed.`);
        process.exit(1);
      }
      maxReplays = parsed;
    }
  }

  fs.mkdirSync(SIM_OUT_DIR, { recursive: true });

  const rawIds = readCsvIds(RAW_INDEX);
  const allIds = [];
  let skippedNonMain = 0;
  for (const id of rawIds) {
    if (isMainServerId(id)) {
      allIds.push(id);
    } else {
      skippedNonMain++;
    }
  }
  console.log(`Skipped ${skippedNonMain} non-main-server replays`);

  if (retryFailed) {
    prepareRetryFailed();
  }

  const doneIds = new Set(readCsvIds(SIM_INDEX));

  const indexExists = fs.existsSync(SIM_INDEX) && fs.statSync(SIM_INDEX).size > 0;
  const indexFd = fs.openSync(SIM_INDEX, 'a');
  if (!indexExists) {
    fs.writeSync(indexFd, SIM_INDEX_HEADER + '\n');
  }

  let processed = 0;
  let okCount = 0;
  const reasonCounts = {};
  const startTime = Date.now();

  try {
    for (const id of allIds) {
      if (processed >= maxReplays) break;
      if (doneIds.has(id)) continue;

      let result;
      try {
        result = resimulateReplay(id);
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        result = {
          row: {
            id,
            ok: false,
            reason: `error: ${msg}`,
            turns: 0,
            n_dec_p1: 0,
            n_dec_p2: 0,
            rating_p1: null,
            rating_p2: null,
            winner: '',
            forfeit: false,
            first_diff: '',
          },
          output: null,
        };
      }

      if (result.row.ok && result.output) {
        const gzPath = path.join(SIM_OUT_DIR, `${id}.json.gz`);
        const gzBuf = zlib.gzipSync(Buffer.from(JSON.stringify(result.output), 'utf8'));
        fs.writeFileSync(gzPath, gzBuf);
        okCount++;
      } else {
        const r = result.row.reason || 'unknown';
        reasonCounts[r] = (reasonCounts[r] || 0) + 1;
      }

      fs.writeSync(indexFd, rowToCsv(result.row) + '\n');
      doneIds.add(id);
      processed++;

      if (processed % 500 === 0) {
        console.log(formatSummary(processed, okCount, reasonCounts, Date.now() - startTime));
      }
    }
  } finally {
    fs.closeSync(indexFd);
  }

  console.log(formatSummary(processed, okCount, reasonCounts, Date.now() - startTime));
  printOverallSummary(SIM_INDEX);
}

main();
