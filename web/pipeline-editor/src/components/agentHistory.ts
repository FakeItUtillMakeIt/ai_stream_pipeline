import { normalizeCards, normalizeTrace, type AgentCard, type AgentTrace } from '../api/agent';
import type { ApiSettings } from '../api/client';

export interface AgentMessage {
  id: number;
  role: 'user' | 'assistant';
  text: string;
  cards?: AgentCard[];
  trace?: AgentTrace[];
}

export interface Chat {
  id: number;
  sessionId: string;
  title: string;
  updated: number;
  messages: AgentMessage[];
  expired?: boolean;
}

export interface History {
  active: number; // 0 is an empty composer, never a saved conversation.
  chats: Chat[];
}

const LEGACY_KEY = 'agentChat';
export const MAX_CHATS = 20;
const MAX_MESSAGES = 60;
const MAX_BYTES = 512 * 1024;

// Keep compatibility with the single-chat cache without storing a second token.
export function chatFingerprint(settings: ApiSettings): string {
  const raw = `${settings.baseUrl || ''}\u0000${settings.token || ''}`;
  let hash = 5381;
  for (let i = 0; i < raw.length; i++) hash = (hash * 33) ^ raw.charCodeAt(i);
  return (hash >>> 0).toString(36);
}

function key(fingerprint: string, role: string) {
  return `agentChat:v2:${role}:${fingerprint}`;
}

function restore(value: unknown): Chat | null {
  if (!value || typeof value !== 'object') return null;
  const data = value as Partial<Chat>;
  if (!Array.isArray(data.messages) || !Number.isSafeInteger(data.id) || !data.id || data.id < 1) return null;
  const messages: AgentMessage[] = [];
  for (const item of data.messages.slice(-MAX_MESSAGES)) {
    if (!item || !['user', 'assistant'].includes(item.role) || typeof item.text !== 'string') continue;
    messages.push({ id: messages.length + 1, role: item.role, text: item.text,
      cards: normalizeCards(item.cards), trace: normalizeTrace(item.trace) });
  }
  if (!messages.length) return null;
  const title = typeof data.title === 'string' ? data.title : messages.find(m => m.role === 'user')?.text;
  return {
    id: data.id, title: title?.slice(0, 80) || '历史对话', messages,
    sessionId: typeof data.sessionId === 'string' ? data.sessionId : '',
    updated: typeof data.updated === 'number' && Number.isFinite(data.updated) ? data.updated : 0,
    expired: data.expired === true,
  };
}

export function readHistory(fingerprint: string, role: string): History {
  const empty: History = { active: 0, chats: [] };
  try {
    const raw = localStorage.getItem(key(fingerprint, role));
    if (!raw) {
      const legacy = JSON.parse(localStorage.getItem(LEGACY_KEY) || 'null');
      if (legacy?.version !== 1 || legacy.fingerprint !== fingerprint) return empty;
      const chat = restore({ ...legacy, id: 1 });
      return chat ? { active: 1, chats: [chat] } : empty;
    }
    const data = JSON.parse(raw);
    if (!Array.isArray(data?.chats)) return empty;
    const chats: Chat[] = [];
    for (const item of data.chats.slice(0, MAX_CHATS)) {
      const chat = restore(item);
      if (chat && !chats.some(c => c.id === chat.id)) chats.push(chat);
    }
    return { active: chats.some(c => c.id === data.active) ? data.active : 0, chats };
  } catch {
    return empty;
  }
}

export function persistHistory(fingerprint: string, role: string, history: History) {
  try {
    const storageKey = key(fingerprint, role);
    if (!history.chats.length) {
      localStorage.removeItem(storageKey);
      return;
    }
    // Keep the selected chat first in the byte budget, then the most recent others.
    // Drop oversized card payloads before dropping the text of a conversation.
    const selected = history.chats.find(chat => chat.id === history.active);
    const ordered = selected
      ? [selected, ...history.chats.filter(chat => chat !== selected)] : history.chats;
    const keep = new Map<number, Chat>();
    let remaining = MAX_BYTES - 64; // JSON envelope and separators
    for (const chat of ordered) {
      const size = new Blob([JSON.stringify(chat)]).size;
      if (size <= remaining) {
        keep.set(chat.id, chat);
        remaining -= size;
        continue;
      }
      const compact = { ...chat, messages: chat.messages.map(({ id, role, text }) => ({ id, role, text })) };
      while (compact.messages.length) {
        const bytes = new Blob([JSON.stringify(compact)]).size;
        if (bytes <= remaining) {
          keep.set(chat.id, compact);
          remaining -= bytes;
          break;
        }
        if (keep.size) break;
        compact.messages.splice(0, Math.ceil(compact.messages.length / 2));
      }
    }
    const chats = history.chats.flatMap(chat => keep.get(chat.id) ?? []);
    localStorage.setItem(storageKey, JSON.stringify({ active: history.active, chats }));
    const legacy = JSON.parse(localStorage.getItem(LEGACY_KEY) || 'null');
    if (legacy?.version === 1 && legacy.fingerprint === fingerprint) localStorage.removeItem(LEGACY_KEY);
  } catch {
    // Quota or privacy settings must not interrupt the live conversation.
  }
}

export function appendMessage(history: History, item: Omit<AgentMessage, 'id'>, now: number, sessionId?: string): History {
  const current = history.chats.find(c => c.id === history.active);
  const previous = current?.messages ?? [];
  const message = { ...item, id: (previous[previous.length - 1]?.id ?? 0) + 1 };
  const chat: Chat = {
    id: current?.id ?? Math.max(1, now, ...history.chats.map(c => c.id + 1)),
    title: current?.title ?? item.text.slice(0, 80),
    updated: now,
    sessionId: sessionId ?? current?.sessionId ?? '',
    messages: [...previous, message].slice(-MAX_MESSAGES),
  };
  return { active: chat.id, chats: [chat, ...history.chats.filter(c => c.id !== chat.id)].slice(0, MAX_CHATS) };
}
