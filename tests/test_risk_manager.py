"""Tests for risk manager."""
import pytest
from datetime import datetime, timedelta

from src.risk.risk_manager import RiskManager, PositionRisk


class TestRiskManager:
    """Tests for RiskManager."""

    def test_initialization(self):
        """Test RiskManager initialization."""
        rm = RiskManager(initial_balance=10000.0)

        assert rm.initial_balance == 10000.0
        assert rm.current_balance == 10000.0
        assert rm.peak_balance == 10000.0
        assert rm.consecutive_losses == 0

    def test_update_balance(self):
        """Test balance updates."""
        rm = RiskManager(initial_balance=10000.0)

        rm.update_balance(11000.0)
        assert rm.current_balance == 11000.0
        assert rm.peak_balance == 11000.0

        rm.update_balance(10500.0)
        assert rm.current_balance == 10500.0
        assert rm.peak_balance == 11000.0

    def test_calculate_position_size(self):
        """Test position sizing calculation."""
        rm = RiskManager(
            initial_balance=10000.0,
            position_size_pct=0.02,
        )

        size = rm.calculate_position_size("BTCUSDT", 50000.0)
        expected = (10000.0 * 0.02) / 50000.0
        assert size == expected

    def test_can_open_position_allowed(self):
        """Test that position can be opened under normal conditions."""
        rm = RiskManager(initial_balance=10000.0)

        result = rm.can_open_position("BTCUSDT")
        assert result.can_trade is True
        assert result.reason == "Trading allowed"

    def test_can_open_position_max_positions_reached(self):
        """Test position blocked when max positions per pair reached."""
        rm = RiskManager(
            initial_balance=10000.0,
            max_positions_per_pair=1,
        )

        rm.add_position("BTCUSDT", 200.0)

        result = rm.can_open_position("BTCUSDT")
        assert result.can_trade is False
        assert "Max positions per pair" in result.reason

    def test_can_open_position_max_exposure_reached(self):
        """Test position blocked when max exposure reached."""
        rm = RiskManager(
            initial_balance=10000.0,
            max_portfolio_exposure=0.10,
        )

        rm.add_position("BTCUSDT", 1000.0)

        result = rm.can_open_position("ETHUSDT")
        assert result.can_trade is False
        assert "exposure" in result.reason.lower()

    def test_record_winning_trade(self):
        """Test recording a winning trade."""
        rm = RiskManager(initial_balance=10000.0)
        rm.consecutive_losses = 2

        rm.record_trade_result("BTCUSDT", pnl=100.0, is_win=True)

        assert rm.consecutive_losses == 0
        assert rm.current_balance == 10100.0

    def test_record_losing_trade(self):
        """Test recording a losing trade."""
        rm = RiskManager(initial_balance=10000.0)

        rm.record_trade_result("BTCUSDT", pnl=-100.0, is_win=False)

        assert rm.consecutive_losses == 1
        assert rm.current_balance == 9900.0

    def test_cooldown_activation(self):
        """Test cooldown activation after consecutive losses."""
        rm = RiskManager(
            initial_balance=10000.0,
            consecutive_loss_limit=3,
            cooldown_minutes=60,
        )

        for _ in range(3):
            rm.record_trade_result("BTCUSDT", pnl=-50.0, is_win=False)

        assert rm.is_in_cooldown() is True
        assert rm.cooldown_until is not None

    def test_cooldown_blocks_trading(self):
        """Test that cooldown blocks new positions."""
        rm = RiskManager(
            initial_balance=10000.0,
            consecutive_loss_limit=1,
        )

        rm.record_trade_result("BTCUSDT", pnl=-50.0, is_win=False)

        result = rm.can_open_position("BTCUSDT")
        assert result.can_trade is False
        assert "cooldown" in result.reason.lower()

    def test_daily_loss_limit(self):
        """Test daily loss limit enforcement."""
        rm = RiskManager(
            initial_balance=10000.0,
            max_daily_loss_pct=0.05,
        )

        rm.record_trade_result("BTCUSDT", pnl=-600.0, is_win=False)

        assert rm.is_daily_loss_exceeded() is True

        result = rm.can_open_position("BTCUSDT")
        assert result.can_trade is False

    def test_drawdown_calculation(self):
        """Test drawdown calculation."""
        rm = RiskManager(initial_balance=10000.0)

        rm.update_balance(12000.0)
        rm.update_balance(10800.0)

        drawdown = rm.get_current_drawdown()
        expected = (12000.0 - 10800.0) / 12000.0
        assert drawdown == pytest.approx(expected)

    def test_max_drawdown_blocks_trading(self):
        """Test that exceeding max drawdown blocks trading."""
        rm = RiskManager(
            initial_balance=10000.0,
            max_drawdown_pct=0.10,
        )

        rm.update_balance(12000.0)
        rm.update_balance(10000.0)

        assert rm.is_max_drawdown_exceeded() is True

        result = rm.can_open_position("BTCUSDT")
        assert result.can_trade is False

    def test_add_remove_position(self):
        """Test adding and removing positions."""
        rm = RiskManager(initial_balance=10000.0)

        rm.add_position("BTCUSDT", 500.0)
        assert rm.active_positions["BTCUSDT"] == 1
        assert rm.total_exposure == 500.0

        rm.add_position("BTCUSDT", 300.0)
        assert rm.active_positions["BTCUSDT"] == 2
        assert rm.total_exposure == 800.0

        rm.remove_position("BTCUSDT", 500.0)
        assert rm.active_positions["BTCUSDT"] == 1
        assert rm.total_exposure == 300.0

        rm.remove_position("BTCUSDT", 300.0)
        assert "BTCUSDT" not in rm.active_positions
        assert rm.total_exposure == 0.0

    def test_risk_summary(self):
        """Test risk summary generation."""
        rm = RiskManager(initial_balance=10000.0)
        rm.add_position("BTCUSDT", 200.0)
        rm.record_trade_result("BTCUSDT", pnl=50.0, is_win=True)

        summary = rm.get_risk_summary()

        assert "current_balance" in summary
        assert "peak_balance" in summary
        assert "current_drawdown" in summary
        assert "active_positions" in summary
        assert "total_exposure" in summary
        assert "consecutive_losses" in summary
        assert "in_cooldown" in summary

    def test_validate_order(self):
        """Test order validation."""
        rm = RiskManager(
            initial_balance=10000.0,
            position_size_pct=0.02,
        )

        is_valid, reason = rm.validate_order(
            symbol="BTCUSDT",
            side="BUY",
            quantity=0.003,
            price=50000.0,
        )
        assert is_valid is True

        is_valid, reason = rm.validate_order(
            symbol="BTCUSDT",
            side="BUY",
            quantity=0.1,
            price=50000.0,
        )
        assert is_valid is False
        assert "exceeds max" in reason.lower()

    def test_reset_daily_stats(self):
        """Test daily stats reset."""
        rm = RiskManager(initial_balance=10000.0)
        rm.record_trade_result("BTCUSDT", pnl=100.0, is_win=True)

        rm.reset_daily_stats()

        today_stats = rm._get_today_stats()
        assert today_stats.starting_balance == rm.current_balance
