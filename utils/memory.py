"""
utils/memory.py — Agent memory system using SQLite
Agents remember past analyses, decisions, and their accuracy.
"""

import sqlite3
import json
import os
from datetime import datetime, timedelta
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class AgentMemory:
    """
    Persistent memory for agents using SQLite.
    Stores: past analyses, decisions, actual outcomes, performance metrics.
    """

    def __init__(self, db_path: str = "./data/agent_memory.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _get_conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    agent_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    analysis_json TEXT NOT NULL,
                    confidence REAL,
                    action TEXT
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence REAL,
                    risk TEXT,
                    price_at_decision REAL,
                    debate_summary TEXT,
                    full_output_json TEXT
                );

                CREATE TABLE IF NOT EXISTS outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER,
                    symbol TEXT,
                    check_timestamp TEXT,
                    price_at_check REAL,
                    price_change_pct REAL,
                    was_correct INTEGER,
                    FOREIGN KEY(decision_id) REFERENCES decisions(id)
                );

                CREATE TABLE IF NOT EXISTS agent_performance (
                    agent_type TEXT PRIMARY KEY,
                    total_analyses INTEGER DEFAULT 0,
                    correct_calls INTEGER DEFAULT 0,
                    avg_confidence REAL DEFAULT 0,
                    last_updated TEXT
                );
            """)
        logger.debug("Memory DB initialized")

    def save_analysis(self, symbol: str, agent_type: str, analysis: dict, confidence: float, action: str = None):
        """Save an agent's analysis to memory."""
        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO analyses (symbol, agent_type, timestamp, analysis_json, confidence, action)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (symbol, agent_type, datetime.now().isoformat(),
                 json.dumps(analysis), confidence, action)
            )

    def save_decision(self, symbol: str, decision: dict, price: float = None) -> int:
        """Save a final decision to memory. Returns decision ID."""
        with self._get_conn() as conn:
            cursor = conn.execute(
                """INSERT INTO decisions
                   (symbol, timestamp, action, confidence, risk, price_at_decision, debate_summary, full_output_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    symbol,
                    datetime.now().isoformat(),
                    decision.get("final_decision", {}).get("action", "HOLD"),
                    decision.get("final_decision", {}).get("confidence", 50),
                    decision.get("final_decision", {}).get("risk", "MEDIUM"),
                    price,
                    decision.get("debate_summary", ""),
                    json.dumps(decision)
                )
            )
            return cursor.lastrowid

    def get_recent_analyses(self, symbol: str, agent_type: str = None, days: int = 7) -> list:
        """Retrieve recent analyses for context."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._get_conn() as conn:
            if agent_type:
                rows = conn.execute(
                    """SELECT timestamp, analysis_json, confidence, action
                       FROM analyses WHERE symbol=? AND agent_type=? AND timestamp>?
                       ORDER BY timestamp DESC LIMIT 10""",
                    (symbol, agent_type, cutoff)
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT timestamp, analysis_json, confidence, action
                       FROM analyses WHERE symbol=? AND timestamp>?
                       ORDER BY timestamp DESC LIMIT 20""",
                    (symbol, cutoff)
                ).fetchall()

        return [
            {
                "timestamp": r[0],
                "analysis": json.loads(r[1]),
                "confidence": r[2],
                "action": r[3]
            }
            for r in rows
        ]

    def get_decision_history(self, symbol: str, limit: int = 10) -> list:
        """Get past decisions for a symbol."""
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT timestamp, action, confidence, risk, price_at_decision, debate_summary
                   FROM decisions WHERE symbol=?
                   ORDER BY timestamp DESC LIMIT ?""",
                (symbol, limit)
            ).fetchall()

        return [
            {
                "timestamp": r[0],
                "action": r[1],
                "confidence": r[2],
                "risk": r[3],
                "price": r[4],
                "debate_summary": r[5]
            }
            for r in rows
        ]

    def get_action_bias(self, symbol: str, days: int = 30) -> dict:
        """Get the historical action distribution for a symbol (avoid recency bias)."""
        history = self.get_decision_history(symbol, limit=20)
        if not history:
            return {"BUY": 0, "SELL": 0, "HOLD": 0, "total": 0}

        counts = {"BUY": 0, "SELL": 0, "HOLD": 0}
        for h in history:
            action = h.get("action", "HOLD")
            counts[action] = counts.get(action, 0) + 1

        total = len(history)
        return {**counts, "total": total}

    def get_context_summary(self, symbol: str) -> str:
        """Generate a natural language context summary for agents."""
        history = self.get_decision_history(symbol, limit=5)
        if not history:
            return f"No prior analysis found for {symbol}."

        latest = history[0]
        actions = [h["action"] for h in history]
        last_action = latest["action"]
        last_confidence = latest["confidence"]
        last_price = latest.get("price", "unknown")

        summary_parts = [
            f"Last {len(history)} analyses of {symbol}:",
            f"Most recent: {last_action} (confidence: {last_confidence:.0f}%) at price ${last_price}",
            f"Recent action sequence: {' → '.join(actions)}",
        ]

        # Detect trend in decisions
        if all(a == "BUY" for a in actions):
            summary_parts.append("Consistent bullish stance across all recent analyses.")
        elif all(a == "SELL" for a in actions):
            summary_parts.append("Consistent bearish stance across all recent analyses.")
        elif actions.count("HOLD") > len(actions) / 2:
            summary_parts.append("Predominantly cautious/neutral stance recently.")

        return " ".join(summary_parts)

    def update_performance(self, agent_type: str, was_correct: bool, confidence: float):
        """Update agent performance metrics."""
        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO agent_performance (agent_type, total_analyses, correct_calls, avg_confidence, last_updated)
                   VALUES (?, 1, ?, ?, ?)
                   ON CONFLICT(agent_type) DO UPDATE SET
                   total_analyses = total_analyses + 1,
                   correct_calls = correct_calls + ?,
                   avg_confidence = (avg_confidence * total_analyses + ?) / (total_analyses + 1),
                   last_updated = ?""",
                (agent_type, int(was_correct), confidence, datetime.now().isoformat(),
                 int(was_correct), confidence, datetime.now().isoformat())
            )

    def get_performance(self, agent_type: str = None) -> dict:
        """Get agent performance metrics."""
        with self._get_conn() as conn:
            if agent_type:
                row = conn.execute(
                    "SELECT * FROM agent_performance WHERE agent_type=?",
                    (agent_type,)
                ).fetchone()
                if not row:
                    return {}
                return {
                    "agent_type": row[0],
                    "total_analyses": row[1],
                    "correct_calls": row[2],
                    "accuracy": round(row[2] / row[1] * 100, 1) if row[1] > 0 else 0,
                    "avg_confidence": round(row[3], 1),
                    "last_updated": row[4]
                }
            else:
                rows = conn.execute("SELECT * FROM agent_performance").fetchall()
                return {
                    r[0]: {
                        "total": r[1],
                        "correct": r[2],
                        "accuracy": round(r[2] / r[1] * 100, 1) if r[1] > 0 else 0,
                        "avg_confidence": round(r[3], 1)
                    }
                    for r in rows
                }
