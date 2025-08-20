import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

class IndustryType(Enum):
    TECHNOLOGY = "Technology"
    MANUFACTURING = "Manufacturing" 
    RETAIL = "Retail"
    HEALTHCARE = "Healthcare"
    FINANCIAL = "Financial Services"
    ENERGY = "Energy"
    UTILITIES = "Utilities"
    REAL_ESTATE = "Real Estate"
    CONSUMER_GOODS = "Consumer Goods"
    TELECOMMUNICATIONS = "Telecommunications"

class CompanySize(Enum):
    SMALL_CAP = "Small Cap"
    MID_CAP = "Mid Cap"
    LARGE_CAP = "Large Cap"
    MEGA_CAP = "Mega Cap"

class RatioCategory(Enum):
    LIQUIDITY = "Liquidity"
    PROFITABILITY = "Profitability"
    LEVERAGE = "Leverage"
    EFFICIENCY = "Efficiency"
    MARKET = "Market"

class RiskLevel(Enum):
    EXCELLENT = "Excellent"
    GOOD = "Good"
    AVERAGE = "Average"
    POOR = "Poor"
    CRITICAL = "Critical"

@dataclass
class FinancialStatement:
    period: date
    # Balance Sheet
    cash_and_equivalents: float
    accounts_receivable: float
    inventory: float
    current_assets: float
    total_assets: float
    accounts_payable: float
    short_term_debt: float
    current_liabilities: float
    long_term_debt: float
    total_liabilities: float
    shareholders_equity: float
    
    # Income Statement
    revenue: float
    cost_of_goods_sold: float
    gross_profit: float
    operating_expenses: float
    operating_income: float
    interest_expense: float
    net_income: float
    
    # Cash Flow Statement
    operating_cash_flow: float
    investing_cash_flow: float
    financing_cash_flow: float
    free_cash_flow: float
    
    # Market Data
    shares_outstanding: float
    market_price_per_share: float = 0.0

@dataclass
class LiquidityRatios:
    current_ratio: float
    quick_ratio: float
    cash_ratio: float
    operating_cash_flow_ratio: float
    net_working_capital: float
    working_capital_ratio: float

@dataclass
class ProfitabilityRatios:
    gross_profit_margin: float
    operating_profit_margin: float
    net_profit_margin: float
    return_on_assets: float
    return_on_equity: float
    return_on_invested_capital: float
    ebitda_margin: float
    earnings_per_share: float

@dataclass
class LeverageRatios:
    debt_to_equity: float
    debt_to_assets: float
    equity_multiplier: float
    interest_coverage_ratio: float
    debt_service_coverage_ratio: float
    long_term_debt_to_equity: float
    times_interest_earned: float

@dataclass
class EfficiencyRatios:
    asset_turnover: float
    inventory_turnover: float
    accounts_receivable_turnover: float
    accounts_payable_turnover: float
    days_sales_outstanding: float
    days_inventory_outstanding: float
    days_payable_outstanding: float
    cash_conversion_cycle: float

@dataclass
class MarketRatios:
    price_to_earnings: float
    price_to_book: float
    price_to_sales: float
    price_to_cash_flow: float
    enterprise_value_to_ebitda: float
    dividend_yield: float
    market_to_book_ratio: float

@dataclass
class RatioAnalysis:
    company_name: str
    period: date
    liquidity: LiquidityRatios
    profitability: ProfitabilityRatios
    leverage: LeverageRatios
    efficiency: EfficiencyRatios
    market: MarketRatios
    overall_score: float
    risk_level: RiskLevel

@dataclass
class IndustryBenchmarks:
    industry: IndustryType
    liquidity_benchmarks: Dict[str, Tuple[float, float, float]]  # (Poor, Average, Good)
    profitability_benchmarks: Dict[str, Tuple[float, float, float]]
    leverage_benchmarks: Dict[str, Tuple[float, float, float]]
    efficiency_benchmarks: Dict[str, Tuple[float, float, float]]

@dataclass
class TrendAnalysis:
    ratio_name: str
    periods: List[date]
    values: List[float]
    trend_direction: str
    volatility: float
    compound_growth_rate: float
    correlation_with_performance: float

class FinancialRatioCalculator:
    def __init__(self):
        self.companies: Dict[str, List[FinancialStatement]] = {}
        self.industry_benchmarks = self._initialize_industry_benchmarks()
        
    def add_financial_statement(self, company_name: str, statement: FinancialStatement):
        """Add financial statement for a company"""
        if company_name not in self.companies:
            self.companies[company_name] = []
        self.companies[company_name].append(statement)
        # Sort by period
        self.companies[company_name].sort(key=lambda x: x.period)
    
    def calculate_liquidity_ratios(self, statement: FinancialStatement) -> LiquidityRatios:
        """Calculate all liquidity ratios"""
        
        # Current Ratio = Current Assets / Current Liabilities
        current_ratio = statement.current_assets / statement.current_liabilities if statement.current_liabilities > 0 else 0
        
        # Quick Ratio = (Current Assets - Inventory) / Current Liabilities
        quick_assets = statement.current_assets - statement.inventory
        quick_ratio = quick_assets / statement.current_liabilities if statement.current_liabilities > 0 else 0
        
        # Cash Ratio = Cash / Current Liabilities
        cash_ratio = statement.cash_and_equivalents / statement.current_liabilities if statement.current_liabilities > 0 else 0
        
        # Operating Cash Flow Ratio = Operating Cash Flow / Current Liabilities
        ocf_ratio = statement.operating_cash_flow / statement.current_liabilities if statement.current_liabilities > 0 else 0
        
        # Net Working Capital = Current Assets - Current Liabilities
        net_working_capital = statement.current_assets - statement.current_liabilities
        
        # Working Capital Ratio = Net Working Capital / Total Assets
        working_capital_ratio = net_working_capital / statement.total_assets if statement.total_assets > 0 else 0
        
        return LiquidityRatios(
            current_ratio=current_ratio,
            quick_ratio=quick_ratio,
            cash_ratio=cash_ratio,
            operating_cash_flow_ratio=ocf_ratio,
            net_working_capital=net_working_capital,
            working_capital_ratio=working_capital_ratio
        )
    
    def calculate_profitability_ratios(self, statement: FinancialStatement) -> ProfitabilityRatios:
        """Calculate all profitability ratios"""
        
        # Gross Profit Margin = Gross Profit / Revenue
        gross_margin = statement.gross_profit / statement.revenue if statement.revenue > 0 else 0
        
        # Operating Profit Margin = Operating Income / Revenue
        operating_margin = statement.operating_income / statement.revenue if statement.revenue > 0 else 0
        
        # Net Profit Margin = Net Income / Revenue
        net_margin = statement.net_income / statement.revenue if statement.revenue > 0 else 0
        
        # Return on Assets = Net Income / Total Assets
        roa = statement.net_income / statement.total_assets if statement.total_assets > 0 else 0
        
        # Return on Equity = Net Income / Shareholders' Equity
        roe = statement.net_income / statement.shareholders_equity if statement.shareholders_equity > 0 else 0
        
        # Return on Invested Capital = Operating Income / (Total Assets - Current Liabilities)
        invested_capital = statement.total_assets - statement.current_liabilities
        roic = statement.operating_income / invested_capital if invested_capital > 0 else 0
        
        # EBITDA Margin = (Operating Income + Depreciation) / Revenue
        # Approximating depreciation as a portion of operating expenses
        estimated_depreciation = statement.operating_expenses * 0.1  # Rough estimate
        ebitda = statement.operating_income + estimated_depreciation
        ebitda_margin = ebitda / statement.revenue if statement.revenue > 0 else 0
        
        # Earnings Per Share = Net Income / Shares Outstanding
        eps = statement.net_income / statement.shares_outstanding if statement.shares_outstanding > 0 else 0
        
        return ProfitabilityRatios(
            gross_profit_margin=gross_margin,
            operating_profit_margin=operating_margin,
            net_profit_margin=net_margin,
            return_on_assets=roa,
            return_on_equity=roe,
            return_on_invested_capital=roic,
            ebitda_margin=ebitda_margin,
            earnings_per_share=eps
        )
    
    def calculate_leverage_ratios(self, statement: FinancialStatement) -> LeverageRatios:
        """Calculate all leverage ratios"""
        
        # Debt-to-Equity = Total Debt / Shareholders' Equity
        total_debt = statement.short_term_debt + statement.long_term_debt
        debt_to_equity = total_debt / statement.shareholders_equity if statement.shareholders_equity > 0 else 0
        
        # Debt-to-Assets = Total Debt / Total Assets
        debt_to_assets = total_debt / statement.total_assets if statement.total_assets > 0 else 0
        
        # Equity Multiplier = Total Assets / Shareholders' Equity
        equity_multiplier = statement.total_assets / statement.shareholders_equity if statement.shareholders_equity > 0 else 0
        
        # Interest Coverage Ratio = Operating Income / Interest Expense
        interest_coverage = statement.operating_income / statement.interest_expense if statement.interest_expense > 0 else float('inf')
        
        # Debt Service Coverage Ratio = Operating Cash Flow / (Interest + Principal)
        # Assuming principal payment is 10% of long-term debt
        principal_payment = statement.long_term_debt * 0.1
        debt_service = statement.interest_expense + principal_payment
        debt_service_coverage = statement.operating_cash_flow / debt_service if debt_service > 0 else float('inf')
        
        # Long-term Debt to Equity = Long-term Debt / Shareholders' Equity
        lt_debt_to_equity = statement.long_term_debt / statement.shareholders_equity if statement.shareholders_equity > 0 else 0
        
        # Times Interest Earned = Operating Income / Interest Expense
        times_interest_earned = interest_coverage
        
        return LeverageRatios(
            debt_to_equity=debt_to_equity,
            debt_to_assets=debt_to_assets,
            equity_multiplier=equity_multiplier,
            interest_coverage_ratio=interest_coverage,
            debt_service_coverage_ratio=debt_service_coverage,
            long_term_debt_to_equity=lt_debt_to_equity,
            times_interest_earned=times_interest_earned
        )
    
    def calculate_efficiency_ratios(self, statement: FinancialStatement) -> EfficiencyRatios:
        """Calculate all efficiency ratios"""
        
        # Asset Turnover = Revenue / Total Assets
        asset_turnover = statement.revenue / statement.total_assets if statement.total_assets > 0 else 0
        
        # Inventory Turnover = COGS / Inventory
        inventory_turnover = statement.cost_of_goods_sold / statement.inventory if statement.inventory > 0 else 0
        
        # Accounts Receivable Turnover = Revenue / Accounts Receivable
        ar_turnover = statement.revenue / statement.accounts_receivable if statement.accounts_receivable > 0 else 0
        
        # Accounts Payable Turnover = COGS / Accounts Payable
        ap_turnover = statement.cost_of_goods_sold / statement.accounts_payable if statement.accounts_payable > 0 else 0
        
        # Days Sales Outstanding = 365 / AR Turnover
        dso = 365 / ar_turnover if ar_turnover > 0 else 0
        
        # Days Inventory Outstanding = 365 / Inventory Turnover
        dio = 365 / inventory_turnover if inventory_turnover > 0 else 0
        
        # Days Payable Outstanding = 365 / AP Turnover
        dpo = 365 / ap_turnover if ap_turnover > 0 else 0
        
        # Cash Conversion Cycle = DSO + DIO - DPO
        cash_conversion_cycle = dso + dio - dpo
        
        return EfficiencyRatios(
            asset_turnover=asset_turnover,
            inventory_turnover=inventory_turnover,
            accounts_receivable_turnover=ar_turnover,
            accounts_payable_turnover=ap_turnover,
            days_sales_outstanding=dso,
            days_inventory_outstanding=dio,
            days_payable_outstanding=dpo,
            cash_conversion_cycle=cash_conversion_cycle
        )
    
    def calculate_market_ratios(self, statement: FinancialStatement) -> MarketRatios:
        """Calculate all market ratios"""
        
        if statement.market_price_per_share == 0:
            # Return empty market ratios if no market data
            return MarketRatios(
                price_to_earnings=0, price_to_book=0, price_to_sales=0,
                price_to_cash_flow=0, enterprise_value_to_ebitda=0,
                dividend_yield=0, market_to_book_ratio=0
            )
        
        market_cap = statement.market_price_per_share * statement.shares_outstanding
        
        # Price-to-Earnings = Market Price / EPS
        eps = statement.net_income / statement.shares_outstanding if statement.shares_outstanding > 0 else 0
        pe_ratio = statement.market_price_per_share / eps if eps > 0 else 0
        
        # Price-to-Book = Market Price / Book Value per Share
        book_value_per_share = statement.shareholders_equity / statement.shares_outstanding if statement.shares_outstanding > 0 else 0
        pb_ratio = statement.market_price_per_share / book_value_per_share if book_value_per_share > 0 else 0
        
        # Price-to-Sales = Market Cap / Revenue
        ps_ratio = market_cap / statement.revenue if statement.revenue > 0 else 0
        
        # Price-to-Cash Flow = Market Cap / Operating Cash Flow
        pcf_ratio = market_cap / statement.operating_cash_flow if statement.operating_cash_flow > 0 else 0
        
        # Enterprise Value to EBITDA
        total_debt = statement.short_term_debt + statement.long_term_debt
        enterprise_value = market_cap + total_debt - statement.cash_and_equivalents
        estimated_depreciation = statement.operating_expenses * 0.1
        ebitda = statement.operating_income + estimated_depreciation
        ev_ebitda = enterprise_value / ebitda if ebitda > 0 else 0
        
        # Dividend Yield (assuming 30% payout ratio as example)
        estimated_dividends = statement.net_income * 0.3
        dividend_per_share = estimated_dividends / statement.shares_outstanding if statement.shares_outstanding > 0 else 0
        dividend_yield = dividend_per_share / statement.market_price_per_share if statement.market_price_per_share > 0 else 0
        
        # Market-to-Book Ratio
        market_to_book = pb_ratio
        
        return MarketRatios(
            price_to_earnings=pe_ratio,
            price_to_book=pb_ratio,
            price_to_sales=ps_ratio,
            price_to_cash_flow=pcf_ratio,
            enterprise_value_to_ebitda=ev_ebitda,
            dividend_yield=dividend_yield,
            market_to_book_ratio=market_to_book
        )
    
    def calculate_comprehensive_analysis(self, company_name: str, period: date) -> Optional[RatioAnalysis]:
        """Calculate comprehensive ratio analysis for a company and period"""
        
        if company_name not in self.companies:
            return None
        
        # Find the statement for the specified period
        statement = None
        for stmt in self.companies[company_name]:
            if stmt.period == period:
                statement = stmt
                break
        
        if not statement:
            return None
        
        # Calculate all ratio categories
        liquidity = self.calculate_liquidity_ratios(statement)
        profitability = self.calculate_profitability_ratios(statement)
        leverage = self.calculate_leverage_ratios(statement)
        efficiency = self.calculate_efficiency_ratios(statement)
        market = self.calculate_market_ratios(statement)
        
        # Calculate overall score (weighted average of key ratios)
        overall_score = self._calculate_overall_score(liquidity, profitability, leverage, efficiency)
        
        # Determine risk level
        risk_level = self._determine_risk_level(overall_score)
        
        return RatioAnalysis(
            company_name=company_name,
            period=period,
            liquidity=liquidity,
            profitability=profitability,
            leverage=leverage,
            efficiency=efficiency,
            market=market,
            overall_score=overall_score,
            risk_level=risk_level
        )
    
    def _calculate_overall_score(self, liquidity: LiquidityRatios, profitability: ProfitabilityRatios, 
                                leverage: LeverageRatios, efficiency: EfficiencyRatios) -> float:
        """Calculate weighted overall financial health score (0-100)"""
        
        # Liquidity score (25% weight)
        liquidity_score = 0
        if liquidity.current_ratio >= 2.0:
            liquidity_score += 25
        elif liquidity.current_ratio >= 1.5:
            liquidity_score += 20
        elif liquidity.current_ratio >= 1.0:
            liquidity_score += 15
        else:
            liquidity_score += 5
        
        if liquidity.quick_ratio >= 1.0:
            liquidity_score += 15
        elif liquidity.quick_ratio >= 0.8:
            liquidity_score += 10
        else:
            liquidity_score += 5
        
        # Profitability score (35% weight)
        profitability_score = 0
        if profitability.return_on_equity >= 0.15:
            profitability_score += 20
        elif profitability.return_on_equity >= 0.10:
            profitability_score += 15
        elif profitability.return_on_equity >= 0.05:
            profitability_score += 10
        else:
            profitability_score += 5
        
        if profitability.net_profit_margin >= 0.10:
            profitability_score += 15
        elif profitability.net_profit_margin >= 0.05:
            profitability_score += 10
        else:
            profitability_score += 5
        
        # Leverage score (25% weight)
        leverage_score = 0
        if leverage.debt_to_equity <= 0.3:
            leverage_score += 15
        elif leverage.debt_to_equity <= 0.6:
            leverage_score += 10
        elif leverage.debt_to_equity <= 1.0:
            leverage_score += 5
        else:
            leverage_score += 0
        
        if leverage.interest_coverage_ratio >= 5.0:
            leverage_score += 10
        elif leverage.interest_coverage_ratio >= 2.5:
            leverage_score += 7
        else:
            leverage_score += 3
        
        # Efficiency score (15% weight)
        efficiency_score = 0
        if efficiency.asset_turnover >= 1.5:
            efficiency_score += 10
        elif efficiency.asset_turnover >= 1.0:
            efficiency_score += 7
        else:
            efficiency_score += 3
        
        if efficiency.cash_conversion_cycle <= 30:
            efficiency_score += 5
        elif efficiency.cash_conversion_cycle <= 60:
            efficiency_score += 3
        else:
            efficiency_score += 1
        
        total_score = liquidity_score + profitability_score + leverage_score + efficiency_score
        return min(100, total_score)
    
    def _determine_risk_level(self, score: float) -> RiskLevel:
        """Determine risk level based on overall score"""
        if score >= 85:
            return RiskLevel.EXCELLENT
        elif score >= 70:
            return RiskLevel.GOOD
        elif score >= 55:
            return RiskLevel.AVERAGE
        elif score >= 40:
            return RiskLevel.POOR
        else:
            return RiskLevel.CRITICAL
    
    def analyze_trends(self, company_name: str, ratio_name: str) -> Optional[TrendAnalysis]:
        """Analyze trends for a specific ratio over time"""
        
        if company_name not in self.companies or len(self.companies[company_name]) < 2:
            return None
        
        statements = self.companies[company_name]
        periods = [stmt.period for stmt in statements]
        values = []
        
        # Extract ratio values for all periods
        for stmt in statements:
            analysis = self.calculate_comprehensive_analysis(company_name, stmt.period)
            if analysis:
                value = self._get_ratio_value(analysis, ratio_name)
                values.append(value)
            else:
                values.append(0)
        
        if len(values) < 2:
            return None
        
        # Calculate trend metrics
        trend_direction = self._calculate_trend_direction(values)
        volatility = np.std(values) / np.mean(values) if np.mean(values) != 0 else 0
        
        # Calculate compound growth rate
        if len(values) >= 2 and values[0] != 0:
            periods_count = len(values) - 1
            cagr = ((values[-1] / values[0]) ** (1/periods_count)) - 1
        else:
            cagr = 0
        
        # Calculate correlation with net income performance
        net_incomes = [stmt.net_income for stmt in statements]
        correlation = np.corrcoef(values, net_incomes)[0, 1] if len(values) == len(net_incomes) and len(values) > 1 else 0
        
        return TrendAnalysis(
            ratio_name=ratio_name,
            periods=periods,
            values=values,
            trend_direction=trend_direction,
            volatility=volatility,
            compound_growth_rate=cagr,
            correlation_with_performance=correlation
        )
    
    def _get_ratio_value(self, analysis: RatioAnalysis, ratio_name: str) -> float:
        """Extract specific ratio value from analysis"""
        ratio_map = {
            'current_ratio': analysis.liquidity.current_ratio,
            'quick_ratio': analysis.liquidity.quick_ratio,
            'return_on_equity': analysis.profitability.return_on_equity,
            'return_on_assets': analysis.profitability.return_on_assets,
            'net_profit_margin': analysis.profitability.net_profit_margin,
            'debt_to_equity': analysis.leverage.debt_to_equity,
            'interest_coverage_ratio': analysis.leverage.interest_coverage_ratio,
            'asset_turnover': analysis.efficiency.asset_turnover,
            'cash_conversion_cycle': analysis.efficiency.cash_conversion_cycle
        }
        return ratio_map.get(ratio_name, 0)
    
    def _calculate_trend_direction(self, values: List[float]) -> str:
        """Calculate trend direction from values"""
        if len(values) < 2:
            return "Insufficient Data"
        
        # Linear regression to determine trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.05:
            return "Improving"
        elif slope < -0.05:
            return "Declining"
        else:
            return "Stable"
    
    def compare_to_industry(self, analysis: RatioAnalysis, industry: IndustryType) -> Dict[str, str]:
        """Compare company ratios to industry benchmarks"""
        
        if industry not in [benchmark.industry for benchmark in self.industry_benchmarks]:
            return {}
        
        benchmark = next(b for b in self.industry_benchmarks if b.industry == industry)
        comparisons = {}
        
        # Liquidity comparisons
        current_bench = benchmark.liquidity_benchmarks.get('current_ratio', (1.0, 1.5, 2.0))
        comparisons['current_ratio'] = self._get_benchmark_rating(analysis.liquidity.current_ratio, current_bench)
        
        quick_bench = benchmark.liquidity_benchmarks.get('quick_ratio', (0.5, 1.0, 1.5))
        comparisons['quick_ratio'] = self._get_benchmark_rating(analysis.liquidity.quick_ratio, quick_bench)
        
        # Profitability comparisons
        roe_bench = benchmark.profitability_benchmarks.get('return_on_equity', (0.05, 0.10, 0.15))
        comparisons['return_on_equity'] = self._get_benchmark_rating(analysis.profitability.return_on_equity, roe_bench)
        
        margin_bench = benchmark.profitability_benchmarks.get('net_profit_margin', (0.02, 0.05, 0.10))
        comparisons['net_profit_margin'] = self._get_benchmark_rating(analysis.profitability.net_profit_margin, margin_bench)
        
        # Leverage comparisons
        debt_bench = benchmark.leverage_benchmarks.get('debt_to_equity', (1.5, 1.0, 0.5))
        comparisons['debt_to_equity'] = self._get_benchmark_rating(analysis.leverage.debt_to_equity, debt_bench, reverse=True)
        
        return comparisons
    
    def _get_benchmark_rating(self, value: float, benchmark: Tuple[float, float, float], reverse: bool = False) -> str:
        """Get benchmark rating (Poor, Average, Good)"""
        poor, average, good = benchmark
        
        if not reverse:
            if value >= good:
                return "Above Industry Average"
            elif value >= average:
                return "Industry Average"
            else:
                return "Below Industry Average"
        else:
            if value <= good:
                return "Above Industry Average"
            elif value <= average:
                return "Industry Average"
            else:
                return "Below Industry Average"
    
    def _initialize_industry_benchmarks(self) -> List[IndustryBenchmarks]:
        """Initialize industry benchmark data"""
        
        benchmarks = []
        
        # Technology Industry
        tech_benchmarks = IndustryBenchmarks(
            industry=IndustryType.TECHNOLOGY,
            liquidity_benchmarks={
                'current_ratio': (1.2, 1.8, 2.5),
                'quick_ratio': (0.8, 1.2, 1.8)
            },
            profitability_benchmarks={
                'return_on_equity': (0.08, 0.15, 0.25),
                'net_profit_margin': (0.05, 0.12, 0.20),
                'return_on_assets': (0.03, 0.08, 0.15)
            },
            leverage_benchmarks={
                'debt_to_equity': (1.0, 0.5, 0.2),
                'interest_coverage_ratio': (3.0, 8.0, 15.0)
            },
            efficiency_benchmarks={
                'asset_turnover': (0.8, 1.2, 1.8),
                'cash_conversion_cycle': (90, 60, 30)
            }
        )
        benchmarks.append(tech_benchmarks)
        
        # Manufacturing Industry
        manufacturing_benchmarks = IndustryBenchmarks(
            industry=IndustryType.MANUFACTURING,
            liquidity_benchmarks={
                'current_ratio': (1.0, 1.5, 2.2),
                'quick_ratio': (0.6, 1.0, 1.4)
            },
            profitability_benchmarks={
                'return_on_equity': (0.06, 0.12, 0.18),
                'net_profit_margin': (0.03, 0.06, 0.12),
                'return_on_assets': (0.02, 0.06, 0.12)
            },
            leverage_benchmarks={
                'debt_to_equity': (1.5, 0.8, 0.4),
                'interest_coverage_ratio': (2.5, 5.0, 10.0)
            },
            efficiency_benchmarks={
                'asset_turnover': (0.6, 1.0, 1.5),
                'cash_conversion_cycle': (120, 80, 50)
            }
        )
        benchmarks.append(manufacturing_benchmarks)
        
        # Retail Industry
        retail_benchmarks = IndustryBenchmarks(
            industry=IndustryType.RETAIL,
            liquidity_benchmarks={
                'current_ratio': (0.8, 1.2, 1.8),
                'quick_ratio': (0.3, 0.6, 1.0)
            },
            profitability_benchmarks={
                'return_on_equity': (0.08, 0.15, 0.22),
                'net_profit_margin': (0.02, 0.04, 0.08),
                'return_on_assets': (0.03, 0.06, 0.10)
            },
            leverage_benchmarks={
                'debt_to_equity': (2.0, 1.2, 0.6),
                'interest_coverage_ratio': (2.0, 4.0, 8.0)
            },
            efficiency_benchmarks={
                'asset_turnover': (1.5, 2.5, 4.0),
                'cash_conversion_cycle': (60, 30, 10)
            }
        )
        benchmarks.append(retail_benchmarks)
        
        return benchmarks

def generate_sample_financial_data() -> Dict[str, List[FinancialStatement]]:
    """Generate comprehensive sample financial data for multiple companies"""
    
    np.random.seed(42)
    companies_data = {}
    
    # Sample companies across different industries
    companies = [
        ("TechGiant Corp", IndustryType.TECHNOLOGY, 3000000000),  # $3B revenue
        ("ManufactureCo Inc", IndustryType.MANUFACTURING, 1500000000),  # $1.5B revenue
        ("RetailChain Ltd", IndustryType.RETAIL, 2000000000),  # $2B revenue
        ("HealthcarePlus", IndustryType.HEALTHCARE, 800000000),  # $800M revenue
        ("UtilitiesPower", IndustryType.UTILITIES, 1200000000),  # $1.2B revenue
    ]
    
    # Generate 3 years of financial data for each company
    for company_name, industry, base_revenue in companies:
        statements = []
        
        for year in range(3):
            period_date = date(2022 + year, 12, 31)
            
            # Revenue with growth
            revenue = base_revenue * (1.05 ** year) * np.random.uniform(0.95, 1.08)
            
            # Industry-specific characteristics
            if industry == IndustryType.TECHNOLOGY:
                gross_margin = 0.65 + np.random.uniform(-0.05, 0.05)
                operating_margin = 0.20 + np.random.uniform(-0.03, 0.03)
                asset_turnover = 0.8 + np.random.uniform(-0.1, 0.2)
                debt_ratio = 0.15 + np.random.uniform(-0.05, 0.10)
            elif industry == IndustryType.MANUFACTURING:
                gross_margin = 0.35 + np.random.uniform(-0.05, 0.05)
                operating_margin = 0.08 + np.random.uniform(-0.02, 0.03)
                asset_turnover = 1.2 + np.random.uniform(-0.2, 0.3)
                debt_ratio = 0.40 + np.random.uniform(-0.10, 0.15)
            elif industry == IndustryType.RETAIL:
                gross_margin = 0.25 + np.random.uniform(-0.03, 0.05)
                operating_margin = 0.05 + np.random.uniform(-0.01, 0.02)
                asset_turnover = 2.5 + np.random.uniform(-0.3, 0.5)
                debt_ratio = 0.50 + np.random.uniform(-0.15, 0.20)
            elif industry == IndustryType.HEALTHCARE:
                gross_margin = 0.55 + np.random.uniform(-0.05, 0.05)
                operating_margin = 0.15 + np.random.uniform(-0.03, 0.03)
                asset_turnover = 1.0 + np.random.uniform(-0.1, 0.2)
                debt_ratio = 0.25 + np.random.uniform(-0.08, 0.12)
            else:  # Utilities
                gross_margin = 0.45 + np.random.uniform(-0.03, 0.03)
                operating_margin = 0.12 + np.random.uniform(-0.02, 0.02)
                asset_turnover = 0.4 + np.random.uniform(-0.05, 0.1)
                debt_ratio = 0.55 + np.random.uniform(-0.10, 0.15)
            
            # Calculate derived figures
            gross_profit = revenue * gross_margin
            cost_of_goods_sold = revenue - gross_profit
            
            operating_income = revenue * operating_margin
            operating_expenses = gross_profit - operating_income
            
            # Interest and taxes
            interest_expense = operating_income * np.random.uniform(0.02, 0.08)
            tax_rate = np.random.uniform(0.20, 0.28)
            net_income = (operating_income - interest_expense) * (1 - tax_rate)
            
            # Balance sheet figures
            total_assets = revenue / asset_turnover
            total_debt = total_assets * debt_ratio
            short_term_debt = total_debt * np.random.uniform(0.2, 0.4)
            long_term_debt = total_debt - short_term_debt
            
            shareholders_equity = total_assets - (total_debt + total_assets * np.random.uniform(0.15, 0.25))
            total_liabilities = total_assets - shareholders_equity
            
            # Current assets and liabilities
            current_assets = total_assets * np.random.uniform(0.25, 0.45)
            cash_and_equivalents = current_assets * np.random.uniform(0.15, 0.35)
            accounts_receivable = current_assets * np.random.uniform(0.20, 0.40)
            inventory = current_assets * np.random.uniform(0.15, 0.35) if industry != IndustryType.TECHNOLOGY else current_assets * 0.05
            
            current_liabilities = current_assets * np.random.uniform(0.6, 1.1)
            accounts_payable = current_liabilities * np.random.uniform(0.30, 0.50)
            
            # Cash flows
            operating_cash_flow = net_income * np.random.uniform(1.1, 1.4)
            investing_cash_flow = -operating_cash_flow * np.random.uniform(0.3, 0.7)
            financing_cash_flow = -operating_cash_flow * np.random.uniform(0.1, 0.3)
            free_cash_flow = operating_cash_flow + investing_cash_flow
            
            # Market data
            shares_outstanding = np.random.uniform(50000000, 200000000)  # 50M to 200M shares
            market_price_per_share = (shareholders_equity / shares_outstanding) * np.random.uniform(1.5, 4.0)
            
            statement = FinancialStatement(
                period=period_date,
                cash_and_equivalents=cash_and_equivalents,
                accounts_receivable=accounts_receivable,
                inventory=inventory,
                current_assets=current_assets,
                total_assets=total_assets,
                accounts_payable=accounts_payable,
                short_term_debt=short_term_debt,
                current_liabilities=current_liabilities,
                long_term_debt=long_term_debt,
                total_liabilities=total_liabilities,
                shareholders_equity=shareholders_equity,
                revenue=revenue,
                cost_of_goods_sold=cost_of_goods_sold,
                gross_profit=gross_profit,
                operating_expenses=operating_expenses,
                operating_income=operating_income,
                interest_expense=interest_expense,
                net_income=net_income,
                operating_cash_flow=operating_cash_flow,
                investing_cash_flow=investing_cash_flow,
                financing_cash_flow=financing_cash_flow,
                free_cash_flow=free_cash_flow,
                shares_outstanding=shares_outstanding,
                market_price_per_share=market_price_per_share
            )
            
            statements.append(statement)
        
        companies_data[company_name] = statements
    
    return companies_data

def create_ratio_visualizations(calculator: FinancialRatioCalculator, company_name: str):
    """Create comprehensive ratio analysis visualizations"""
    
    if company_name not in calculator.companies:
        print(f"No data found for {company_name}")
        return
    
    statements = calculator.companies[company_name]
    if not statements:
        return
    
    # Calculate ratios for all periods
    analyses = []
    for stmt in statements:
        analysis = calculator.calculate_comprehensive_analysis(company_name, stmt.period)
        if analysis:
            analyses.append(analysis)
    
    if not analyses:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    periods = [analysis.period.year for analysis in analyses]
    
    # 1. Liquidity Ratios
    current_ratios = [analysis.liquidity.current_ratio for analysis in analyses]
    quick_ratios = [analysis.liquidity.quick_ratio for analysis in analyses]
    
    axes[0, 0].plot(periods, current_ratios, marker='o', linewidth=2, label='Current Ratio')
    axes[0, 0].plot(periods, quick_ratios, marker='s', linewidth=2, label='Quick Ratio')
    axes[0, 0].axhline(y=2.0, color='green', linestyle='--', alpha=0.7, label='Good (2.0)')
    axes[0, 0].axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Minimum (1.0)')
    axes[0, 0].set_title('Liquidity Ratios')
    axes[0, 0].set_ylabel('Ratio')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Profitability Ratios
    roe_values = [analysis.profitability.return_on_equity * 100 for analysis in analyses]
    roa_values = [analysis.profitability.return_on_assets * 100 for analysis in analyses]
    net_margin_values = [analysis.profitability.net_profit_margin * 100 for analysis in analyses]
    
    axes[0, 1].plot(periods, roe_values, marker='o', linewidth=2, label='ROE (%)')
    axes[0, 1].plot(periods, roa_values, marker='s', linewidth=2, label='ROA (%)')
    axes[0, 1].plot(periods, net_margin_values, marker='^', linewidth=2, label='Net Margin (%)')
    axes[0, 1].axhline(y=15, color='green', linestyle='--', alpha=0.7, label='Good ROE (15%)')
    axes[0, 1].set_title('Profitability Ratios')
    axes[0, 1].set_ylabel('Percentage (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Leverage Ratios
    debt_equity_ratios = [analysis.leverage.debt_to_equity for analysis in analyses]
    interest_coverage = [min(analysis.leverage.interest_coverage_ratio, 20) for analysis in analyses]  # Cap at 20 for visualization
    
    ax3_twin = axes[0, 2].twinx()
    line1 = axes[0, 2].plot(periods, debt_equity_ratios, marker='o', linewidth=2, color='red', label='Debt/Equity')
    line2 = ax3_twin.plot(periods, interest_coverage, marker='s', linewidth=2, color='blue', label='Interest Coverage')
    
    axes[0, 2].axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Moderate (1.0)')
    axes[0, 2].axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Good (0.5)')
    
    axes[0, 2].set_title('Leverage Ratios')
    axes[0, 2].set_ylabel('Debt/Equity Ratio', color='red')
    ax3_twin.set_ylabel('Interest Coverage', color='blue')
    
    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    axes[0, 2].legend(lines, labels, loc='upper left')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Efficiency Ratios
    asset_turnover = [analysis.efficiency.asset_turnover for analysis in analyses]
    cash_cycle = [analysis.efficiency.cash_conversion_cycle for analysis in analyses]
    
    ax4_twin = axes[1, 0].twinx()
    line1 = axes[1, 0].plot(periods, asset_turnover, marker='o', linewidth=2, color='green', label='Asset Turnover')
    line2 = ax4_twin.plot(periods, cash_cycle, marker='s', linewidth=2, color='purple', label='Cash Cycle (Days)')
    
    axes[1, 0].set_title('Efficiency Ratios')
    axes[1, 0].set_ylabel('Asset Turnover', color='green')
    ax4_twin.set_ylabel('Cash Conversion Cycle', color='purple')
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    axes[1, 0].legend(lines, labels, loc='upper left')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Overall Scores
    overall_scores = [analysis.overall_score for analysis in analyses]
    colors = ['red' if score < 40 else 'orange' if score < 55 else 'yellow' if score < 70 else 'lightgreen' if score < 85 else 'green' for score in overall_scores]
    
    bars = axes[1, 1].bar(periods, overall_scores, color=colors, alpha=0.7)
    axes[1, 1].axhline(y=70, color='green', linestyle='--', alpha=0.7, label='Good (70)')
    axes[1, 1].axhline(y=55, color='orange', linestyle='--', alpha=0.7, label='Average (55)')
    axes[1, 1].set_title('Overall Financial Health Score')
    axes[1, 1].set_ylabel('Score (0-100)')
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].legend()
    
    # Add score labels on bars
    for bar, score in zip(bars, overall_scores):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                       f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 6. Market Ratios (if available)
    if analyses[0].market.price_to_earnings > 0:
        pe_ratios = [analysis.market.price_to_earnings for analysis in analyses]
        pb_ratios = [analysis.market.price_to_book for analysis in analyses]
        
        axes[1, 2].plot(periods, pe_ratios, marker='o', linewidth=2, label='P/E Ratio')
        axes[1, 2].plot(periods, pb_ratios, marker='s', linewidth=2, label='P/B Ratio')
        axes[1, 2].set_title('Market Ratios')
        axes[1, 2].set_ylabel('Ratio')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    else:
        axes[1, 2].text(0.5, 0.5, 'Market Data\nNot Available', ha='center', va='center',
                       transform=axes[1, 2].transAxes, fontsize=14)
        axes[1, 2].set_title('Market Ratios')
    
    plt.suptitle(f'{company_name} - Financial Ratio Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'financial_ratios_{company_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_industry_comparison_chart(calculator: FinancialRatioCalculator, companies: List[str]):
    """Create industry comparison visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    company_data = []
    
    for company_name in companies:
        if company_name in calculator.companies and calculator.companies[company_name]:
            latest_statement = calculator.companies[company_name][-1]
            analysis = calculator.calculate_comprehensive_analysis(company_name, latest_statement.period)
            
            if analysis:
                company_data.append({
                    'name': company_name,
                    'current_ratio': analysis.liquidity.current_ratio,
                    'roe': analysis.profitability.return_on_equity * 100,
                    'debt_equity': analysis.leverage.debt_to_equity,
                    'asset_turnover': analysis.efficiency.asset_turnover,
                    'overall_score': analysis.overall_score
                })
    
    if not company_data:
        return
    
    company_names = [data['name'] for data in company_data]
    
    # 1. Current Ratio Comparison
    current_ratios = [data['current_ratio'] for data in company_data]
    colors = ['green' if cr >= 2.0 else 'yellow' if cr >= 1.5 else 'red' for cr in current_ratios]
    
    bars1 = axes[0, 0].bar(company_names, current_ratios, color=colors, alpha=0.7)
    axes[0, 0].axhline(y=2.0, color='green', linestyle='--', alpha=0.7, label='Good (2.0)')
    axes[0, 0].axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Minimum (1.0)')
    axes[0, 0].set_title('Current Ratio Comparison')
    axes[0, 0].set_ylabel('Current Ratio')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].legend()
    
    for bar, value in zip(bars1, current_ratios):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                       f'{value:.2f}', ha='center', va='bottom')
    
    # 2. ROE Comparison
    roe_values = [data['roe'] for data in company_data]
    colors = ['green' if roe >= 15 else 'yellow' if roe >= 10 else 'red' for roe in roe_values]
    
    bars2 = axes[0, 1].bar(company_names, roe_values, color=colors, alpha=0.7)
    axes[0, 1].axhline(y=15, color='green', linestyle='--', alpha=0.7, label='Good (15%)')
    axes[0, 1].axhline(y=10, color='orange', linestyle='--', alpha=0.7, label='Average (10%)')
    axes[0, 1].set_title('Return on Equity Comparison')
    axes[0, 1].set_ylabel('ROE (%)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].legend()
    
    for bar, value in zip(bars2, roe_values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{value:.1f}%', ha='center', va='bottom')
    
    # 3. Debt-to-Equity Comparison
    debt_equity_values = [data['debt_equity'] for data in company_data]
    colors = ['green' if de <= 0.5 else 'yellow' if de <= 1.0 else 'red' for de in debt_equity_values]
    
    bars3 = axes[1, 0].bar(company_names, debt_equity_values, color=colors, alpha=0.7)
    axes[1, 0].axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Good (0.5)')
    axes[1, 0].axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='Moderate (1.0)')
    axes[1, 0].set_title('Debt-to-Equity Comparison')
    axes[1, 0].set_ylabel('Debt/Equity Ratio')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].legend()
    
    for bar, value in zip(bars3, debt_equity_values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{value:.2f}', ha='center', va='bottom')
    
    # 4. Overall Score Comparison
    overall_scores = [data['overall_score'] for data in company_data]
    colors = ['green' if score >= 85 else 'lightgreen' if score >= 70 else 'yellow' if score >= 55 else 'orange' if score >= 40 else 'red' for score in overall_scores]
    
    bars4 = axes[1, 1].bar(company_names, overall_scores, color=colors, alpha=0.7)
    axes[1, 1].axhline(y=85, color='green', linestyle='--', alpha=0.7, label='Excellent (85)')
    axes[1, 1].axhline(y=70, color='lightgreen', linestyle='--', alpha=0.7, label='Good (70)')
    axes[1, 1].axhline(y=55, color='orange', linestyle='--', alpha=0.7, label='Average (55)')
    axes[1, 1].set_title('Overall Financial Health Score')
    axes[1, 1].set_ylabel('Score (0-100)')
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].legend()
    
    for bar, value in zip(bars4, overall_scores):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                       f'{value:.1f}', ha='center', va='bottom')
    
    plt.suptitle('Cross-Company Financial Ratio Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('company_ratio_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("=== Financial Ratio Calculator ===\n")
    
    # Initialize calculator
    calculator = FinancialRatioCalculator()
    
    print("Generating comprehensive financial datasets...")
    sample_data = generate_sample_financial_data()
    
    # Load data into calculator
    for company_name, statements in sample_data.items():
        for statement in statements:
            calculator.add_financial_statement(company_name, statement)
    
    print(f"Loaded financial data for {len(sample_data)} companies over 3 years\n")
    
    # Display companies
    for company_name in sample_data.keys():
        print(f"- {company_name}")
    print()
    
    # Analyze each company
    for company_name, statements in sample_data.items():
        print(f"\n{'='*60}")
        print(f"{company_name.upper()} FINANCIAL RATIO ANALYSIS")
        print(f"{'='*60}")
        
        # Get latest analysis
        latest_statement = statements[-1]
        analysis = calculator.calculate_comprehensive_analysis(company_name, latest_statement.period)
        
        if not analysis:
            print("Unable to calculate ratios for this company")
            continue
        
        print(f"\nPeriod: {analysis.period}")
        print(f"Overall Financial Health Score: {analysis.overall_score:.1f}/100")
        print(f"Risk Level: {analysis.risk_level.value}")
        
        # Liquidity Analysis
        print(f"\n=== LIQUIDITY RATIOS ===")
        print(f"Current Ratio: {analysis.liquidity.current_ratio:.2f}")
        print(f"Quick Ratio: {analysis.liquidity.quick_ratio:.2f}")
        print(f"Cash Ratio: {analysis.liquidity.cash_ratio:.2f}")
        print(f"Operating Cash Flow Ratio: {analysis.liquidity.operating_cash_flow_ratio:.2f}")
        print(f"Net Working Capital: ${analysis.liquidity.net_working_capital:,.0f}")
        
        # Liquidity Assessment
        if analysis.liquidity.current_ratio >= 2.0:
            print("LIQUIDITY: Excellent - Strong ability to meet short-term obligations")
        elif analysis.liquidity.current_ratio >= 1.5:
            print("LIQUIDITY: Good - Adequate liquidity position")
        elif analysis.liquidity.current_ratio >= 1.0:
            print("LIQUIDITY: Average - Meeting minimum liquidity requirements")
        else:
            print("LIQUIDITY: Poor - Potential difficulty meeting short-term obligations")
        
        # Profitability Analysis
        print(f"\n=== PROFITABILITY RATIOS ===")
        print(f"Gross Profit Margin: {analysis.profitability.gross_profit_margin*100:.1f}%")
        print(f"Operating Profit Margin: {analysis.profitability.operating_profit_margin*100:.1f}%")
        print(f"Net Profit Margin: {analysis.profitability.net_profit_margin*100:.1f}%")
        print(f"Return on Assets (ROA): {analysis.profitability.return_on_assets*100:.1f}%")
        print(f"Return on Equity (ROE): {analysis.profitability.return_on_equity*100:.1f}%")
        print(f"Return on Invested Capital: {analysis.profitability.return_on_invested_capital*100:.1f}%")
        print(f"EBITDA Margin: {analysis.profitability.ebitda_margin*100:.1f}%")
        print(f"Earnings Per Share: ${analysis.profitability.earnings_per_share:.2f}")
        
        # Profitability Assessment
        if analysis.profitability.return_on_equity >= 0.20:
            print("PROFITABILITY: Excellent - Outstanding returns to shareholders")
        elif analysis.profitability.return_on_equity >= 0.15:
            print("PROFITABILITY: Good - Strong profitability performance")
        elif analysis.profitability.return_on_equity >= 0.10:
            print("PROFITABILITY: Average - Adequate profitability")
        else:
            print("PROFITABILITY: Poor - Below average returns")
        
        # Leverage Analysis
        print(f"\n=== LEVERAGE RATIOS ===")
        print(f"Debt-to-Equity: {analysis.leverage.debt_to_equity:.2f}")
        print(f"Debt-to-Assets: {analysis.leverage.debt_to_assets:.2f}")
        print(f"Equity Multiplier: {analysis.leverage.equity_multiplier:.2f}")
        
        if analysis.leverage.interest_coverage_ratio == float('inf'):
            print(f"Interest Coverage Ratio: No Interest Expense")
        else:
            print(f"Interest Coverage Ratio: {analysis.leverage.interest_coverage_ratio:.2f}")
        
        print(f"Long-term Debt-to-Equity: {analysis.leverage.long_term_debt_to_equity:.2f}")
        
        # Leverage Assessment
        if analysis.leverage.debt_to_equity <= 0.3:
            print("LEVERAGE: Excellent - Conservative debt levels")
        elif analysis.leverage.debt_to_equity <= 0.6:
            print("LEVERAGE: Good - Moderate debt levels")
        elif analysis.leverage.debt_to_equity <= 1.0:
            print("LEVERAGE: Average - Acceptable debt levels")
        else:
            print("LEVERAGE: High - Elevated financial risk")
        
        # Efficiency Analysis
        print(f"\n=== EFFICIENCY RATIOS ===")
        print(f"Asset Turnover: {analysis.efficiency.asset_turnover:.2f}")
        print(f"Inventory Turnover: {analysis.efficiency.inventory_turnover:.2f}")
        print(f"Accounts Receivable Turnover: {analysis.efficiency.accounts_receivable_turnover:.2f}")
        print(f"Days Sales Outstanding: {analysis.efficiency.days_sales_outstanding:.0f} days")
        print(f"Days Inventory Outstanding: {analysis.efficiency.days_inventory_outstanding:.0f} days")
        print(f"Cash Conversion Cycle: {analysis.efficiency.cash_conversion_cycle:.0f} days")
        
        # Efficiency Assessment
        if analysis.efficiency.cash_conversion_cycle <= 30:
            print("EFFICIENCY: Excellent - Fast cash conversion")
        elif analysis.efficiency.cash_conversion_cycle <= 60:
            print("EFFICIENCY: Good - Reasonable cash conversion")
        elif analysis.efficiency.cash_conversion_cycle <= 90:
            print("EFFICIENCY: Average - Adequate efficiency")
        else:
            print("EFFICIENCY: Poor - Slow cash conversion")
        
        # Market Ratios (if available)
        if analysis.market.price_to_earnings > 0:
            print(f"\n=== MARKET RATIOS ===")
            print(f"Price-to-Earnings: {analysis.market.price_to_earnings:.2f}")
            print(f"Price-to-Book: {analysis.market.price_to_book:.2f}")
            print(f"Price-to-Sales: {analysis.market.price_to_sales:.2f}")
            print(f"Enterprise Value/EBITDA: {analysis.market.enterprise_value_to_ebitda:.2f}")
            print(f"Dividend Yield: {analysis.market.dividend_yield*100:.2f}%")
        
        # Trend Analysis
        print(f"\n=== TREND ANALYSIS ===")
        key_ratios = ['current_ratio', 'return_on_equity', 'debt_to_equity', 'asset_turnover']
        
        for ratio_name in key_ratios:
            trend = calculator.analyze_trends(company_name, ratio_name)
            if trend:
                print(f"\n{ratio_name.replace('_', ' ').title()}:")
                print(f"  Trend: {trend.trend_direction}")
                print(f"  Growth Rate: {trend.compound_growth_rate*100:+.1f}% annually")
                print(f"  Volatility: {trend.volatility:.2f}")
                if abs(trend.correlation_with_performance) > 0.5:
                    print(f"  Correlation with Performance: {trend.correlation_with_performance:+.2f} ({'Strong' if abs(trend.correlation_with_performance) > 0.7 else 'Moderate'})")
        
        # Industry Comparison (example for Technology companies)
        if "Tech" in company_name:
            print(f"\n=== INDUSTRY COMPARISON (Technology) ===")
            comparisons = calculator.compare_to_industry(analysis, IndustryType.TECHNOLOGY)
            for ratio, comparison in comparisons.items():
                print(f"{ratio.replace('_', ' ').title()}: {comparison}")
        
        # Key Insights
        print(f"\n=== KEY INSIGHTS ===")
        
        # Strengths
        strengths = []
        if analysis.liquidity.current_ratio >= 2.0:
            strengths.append("Strong liquidity position")
        if analysis.profitability.return_on_equity >= 0.15:
            strengths.append("High return on equity")
        if analysis.leverage.debt_to_equity <= 0.5:
            strengths.append("Conservative debt levels")
        if analysis.efficiency.cash_conversion_cycle <= 60:
            strengths.append("Efficient cash management")
        
        if strengths:
            print("Strengths:")
            for strength in strengths:
                print(f"  + {strength}")
        
        # Areas for Improvement
        concerns = []
        if analysis.liquidity.current_ratio < 1.0:
            concerns.append("Liquidity concerns - may struggle with short-term obligations")
        if analysis.profitability.return_on_equity < 0.05:
            concerns.append("Low profitability - poor returns to shareholders")
        if analysis.leverage.debt_to_equity > 1.5:
            concerns.append("High debt levels - elevated financial risk")
        if analysis.efficiency.cash_conversion_cycle > 120:
            concerns.append("Slow cash conversion - inefficient operations")
        
        if concerns:
            print("\nAreas for Improvement:")
            for concern in concerns:
                print(f"  - {concern}")
        
        # Overall Assessment
        print(f"\n=== OVERALL ASSESSMENT ===")
        if analysis.overall_score >= 85:
            print("EXCELLENT: Outstanding financial health across all metrics")
        elif analysis.overall_score >= 70:
            print("GOOD: Strong financial position with minor areas for improvement")
        elif analysis.overall_score >= 55:
            print("AVERAGE: Adequate financial health but monitor key metrics")
        elif analysis.overall_score >= 40:
            print("POOR: Significant financial challenges requiring attention")
        else:
            print("CRITICAL: Serious financial distress - immediate action required")
    
    # Cross-company comparison
    print(f"\n{'='*60}")
    print("CROSS-COMPANY RATIO COMPARISON")
    print(f"{'='*60}")
    
    comparison_data = []
    for company_name, statements in sample_data.items():
        latest_statement = statements[-1]
        analysis = calculator.calculate_comprehensive_analysis(company_name, latest_statement.period)
        
        if analysis:
            comparison_data.append({
                'Company': company_name,
                'Overall Score': f"{analysis.overall_score:.1f}",
                'Current Ratio': f"{analysis.liquidity.current_ratio:.2f}",
                'ROE': f"{analysis.profitability.return_on_equity*100:.1f}%",
                'Debt/Equity': f"{analysis.leverage.debt_to_equity:.2f}",
                'Asset Turnover': f"{analysis.efficiency.asset_turnover:.2f}",
                'Risk Level': analysis.risk_level.value
            })
    
    print(f"\n{'Company':<20} {'Score':<8} {'Current':<8} {'ROE':<8} {'D/E':<8} {'Asset TO':<10} {'Risk':<10}")
    print("-" * 85)
    for data in comparison_data:
        print(f"{data['Company']:<20} {data['Overall Score']:<8} {data['Current Ratio']:<8} "
              f"{data['ROE']:<8} {data['Debt/Equity']:<8} {data['Asset Turnover']:<10} {data['Risk Level']:<10}")
    
    # Best performers
    print(f"\n=== TOP PERFORMERS ===")
    
    # Highest overall score
    best_overall = max(comparison_data, key=lambda x: float(x['Overall Score']))
    print(f"Best Overall Financial Health: {best_overall['Company']} (Score: {best_overall['Overall Score']})")
    
    # Best liquidity
    best_liquidity = max(comparison_data, key=lambda x: float(x['Current Ratio']))
    print(f"Best Liquidity: {best_liquidity['Company']} (Current Ratio: {best_liquidity['Current Ratio']})")
    
    # Best profitability
    best_roe = max(comparison_data, key=lambda x: float(x['ROE'].replace('%', '')))
    print(f"Best Profitability: {best_roe['Company']} (ROE: {best_roe['ROE']})")
    
    # Most conservative leverage
    best_leverage = min(comparison_data, key=lambda x: float(x['Debt/Equity']))
    print(f"Most Conservative Leverage: {best_leverage['Company']} (D/E: {best_leverage['Debt/Equity']})")
    
    print(f"\n=== GENERATING VISUALIZATIONS ===")
    
    # Create visualizations for featured companies
    featured_companies = list(sample_data.keys())[:2]  # First two companies
    
    for company_name in featured_companies:
        create_ratio_visualizations(calculator, company_name)
        print(f"Ratio analysis chart for {company_name} saved as 'financial_ratios_{company_name.replace(' ', '_')}.png'")
    
    # Create industry comparison
    create_industry_comparison_chart(calculator, list(sample_data.keys()))
    print("Cross-company comparison chart saved as 'company_ratio_comparison.png'")
    
    # Generate comprehensive report
    print(f"\nGenerating detailed report...")
    
    report_lines = [
        "=== COMPREHENSIVE FINANCIAL RATIO ANALYSIS REPORT ===\n",
        f"Report Date: {date.today()}",
        f"Companies Analyzed: {len(sample_data)}",
        f"Analysis Period: 3 Years (2022-2024)\n",
        
        "EXECUTIVE SUMMARY:",
        f"- Financial health scores range from {min(float(d['Overall Score']) for d in comparison_data):.1f} to {max(float(d['Overall Score']) for d in comparison_data):.1f}",
        f"- Average current ratio across companies: {np.mean([float(d['Current Ratio']) for d in comparison_data]):.2f}",
        f"- Average ROE across companies: {np.mean([float(d['ROE'].replace('%', '')) for d in comparison_data]):.1f}%",
        f"- Industry representation: Technology, Manufacturing, Retail, Healthcare, Utilities\n"
    ]
    
    for company_name, statements in sample_data.items():
        latest_statement = statements[-1]
        analysis = calculator.calculate_comprehensive_analysis(company_name, latest_statement.period)
        
        if analysis:
            report_lines.extend([
                f"\n{company_name.upper()}:",
                f"- Overall Score: {analysis.overall_score:.1f}/100 ({analysis.risk_level.value})",
                f"- Liquidity: Current Ratio {analysis.liquidity.current_ratio:.2f}, Quick Ratio {analysis.liquidity.quick_ratio:.2f}",
                f"- Profitability: ROE {analysis.profitability.return_on_equity*100:.1f}%, Net Margin {analysis.profitability.net_profit_margin*100:.1f}%",
                f"- Leverage: D/E {analysis.leverage.debt_to_equity:.2f}, Interest Coverage {analysis.leverage.interest_coverage_ratio:.1f}x",
                f"- Efficiency: Asset Turnover {analysis.efficiency.asset_turnover:.2f}, Cash Cycle {analysis.efficiency.cash_conversion_cycle:.0f} days"
            ])
    
    report_lines.extend([
        "\nKEY FINDINGS:",
        f"- {len([d for d in comparison_data if d['Risk Level'] in ['Excellent', 'Good']])} companies show strong financial health",
        f"- Technology companies demonstrate higher profitability margins",
        f"- Manufacturing companies show moderate leverage levels",
        f"- Retail companies exhibit high asset turnover efficiency",
        
        "\nRECOMMENDATIONS:",
        "- Monitor liquidity ratios for companies below 1.5 current ratio",
        "- Focus on improving profitability for companies with ROE below 10%",
        "- Consider debt reduction for companies with D/E above 1.0",
        "- Optimize working capital for companies with cash cycles above 90 days",
        "- Implement industry benchmarking for ongoing performance assessment"
    ])
    
    with open('financial_ratio_analysis_report.txt', 'w') as f:
        f.write('\n'.join(report_lines))
    
    print("Comprehensive report saved as 'financial_ratio_analysis_report.txt'")
    print(f"\nFinancial ratio analysis completed!")

if __name__ == "__main__":
    main()