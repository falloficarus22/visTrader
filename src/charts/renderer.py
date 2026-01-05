"""
Chart rendering using mplfinance.

Creates standardized chart images for ViT model training,
with order block zones, market structure, and trade annotations.
"""

from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import mplfinance as mpf
from PIL import Image
from loguru import logger

from ..config import config, PROJECT_ROOT
from ..order_blocks.detector import OrderBlock, OrderBlockType, OrderBlockStatus
from ..order_blocks.advanced_features import FairValueGap, FVGType, LiquiditySweep, LiquidityType


class ChartRenderer:
    """
    Renders candlestick charts with order block annotations.
    
    Features:
    - Consistent styling for ML training
    - Order block zone visualization
    - Market structure annotations
    - Entry/exit markers
    - Volume integration
    """
    
    def __init__(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        candle_count: Optional[int] = None,
        style: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize chart renderer.
        
        Args:
            width: Chart width in pixels
            height: Chart height in pixels
            candle_count: Number of candles to display
            style: Custom style overrides
        """
        self.width = width or config.charts.width
        self.height = height or config.charts.height
        self.candle_count = candle_count or config.charts.candle_count
        
        # Create mplfinance style
        self.mpf_style = self._create_style(style)
        
        # DPI calculation for pixel-perfect sizing
        self.dpi = 100
        self.fig_width = self.width / self.dpi
        self.fig_height = self.height / self.dpi
    
    def _create_style(self, style_overrides: Optional[Dict] = None) -> Dict:
        """
        Create mplfinance style configuration.
        
        Args:
            style_overrides: Optional style overrides
            
        Returns:
            mplfinance style dictionary
        """
        base_style = mpf.make_mpf_style(
            base_mpf_style='nightclouds',
            marketcolors=mpf.make_marketcolors(
                up=config.charts.color_up,
                down=config.charts.color_down,
                edge='inherit',
                wick='inherit',
                volume={'up': config.charts.color_up, 'down': config.charts.color_down},
            ),
            facecolor=config.charts.background,
            figcolor=config.charts.background,
            gridcolor='#252930',
            gridstyle='--',
            gridaxis='both',
            y_on_right=True,
        )
        
        if style_overrides:
            base_style.update(style_overrides)
        
        return base_style
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare DataFrame for mplfinance.
        
        Args:
            df: Raw OHLCV DataFrame
            
        Returns:
            Cleaned DataFrame ready for rendering
        """
        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.copy()
            if 'timestamp' in df.columns:
                df.set_index('timestamp', inplace=True)
            df.index = pd.to_datetime(df.index)
        
        # Ensure required columns
        required = ['open', 'high', 'low', 'close', 'volume']
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Trim to candle count
        if len(df) > self.candle_count:
            df = df.iloc[-self.candle_count:]
        
        return df.copy()
    
    def _create_order_block_addplot(
        self,
        df: pd.DataFrame,
        order_blocks: List[OrderBlock],
    ) -> List[mpf.make_addplot]:
        """
        Create addplot objects for order block zones.
        
        Note: mplfinance has limited support for rectangles,
        so we'll use horizontal lines and fill between.
        
        Args:
            df: OHLCV DataFrame
            order_blocks: List of order blocks to render
            
        Returns:
            List of addplot objects
        """
        addplots = []
        
        # Create zone arrays for bullish and bearish OBs
        bullish_high = pd.Series(index=df.index, dtype=float)
        bullish_low = pd.Series(index=df.index, dtype=float)
        bearish_high = pd.Series(index=df.index, dtype=float)
        bearish_low = pd.Series(index=df.index, dtype=float)
        
        for ob in order_blocks:
            if ob.formation_timestamp not in df.index:
                continue
            
            # Find the range where OB is visible
            start_idx = df.index.get_loc(ob.formation_timestamp)
            
            # Extend zone to end of data (or until broken)
            for i in range(start_idx, len(df)):
                if ob.is_bullish():
                    bullish_high.iloc[i] = ob.zone_high
                    bullish_low.iloc[i] = ob.zone_low
                else:
                    bearish_high.iloc[i] = ob.zone_high
                    bearish_low.iloc[i] = ob.zone_low
        
        # Add bullish zone
        if bullish_high.notna().any():
            addplots.append(mpf.make_addplot(
                bullish_high,
                type='line',
                color='#26a69a',
                alpha=0.3,
                secondary_y=False,
            ))
            addplots.append(mpf.make_addplot(
                bullish_low,
                type='line',
                color='#26a69a',
                alpha=0.3,
                secondary_y=False,
            ))
        
        # Add bearish zone
        if bearish_high.notna().any():
            addplots.append(mpf.make_addplot(
                bearish_high,
                type='line',
                color='#ef5350',
                alpha=0.3,
                secondary_y=False,
            ))
            addplots.append(mpf.make_addplot(
                bearish_low,
                type='line',
                color='#ef5350',
                alpha=0.3,
                secondary_y=False,
            ))
        
        return addplots
    
    def render_chart(
        self,
        df: pd.DataFrame,
        order_blocks: Optional[List[OrderBlock]] = None,
        show_volume: bool = True,
        title: Optional[str] = None,
        save_path: Optional[Path] = None,
        return_figure: bool = False,
    ) -> Optional[plt.Figure]:
        """
        Render a candlestick chart with optional annotations.
        
        Args:
            df: OHLCV DataFrame
            order_blocks: List of order blocks to annotate
            show_volume: Whether to show volume panel
            title: Optional chart title
            save_path: Path to save the image
            return_figure: Return figure instead of saving
            
        Returns:
            Figure object if return_figure=True, else None
        """
        df = self._prepare_data(df)
        
        # Build addplots for order blocks
        addplots = []
        if order_blocks:
            addplots.extend(self._create_order_block_addplot(df, order_blocks))
        
        # Create figure
        fig, axes = mpf.plot(
            df,
            type='candle',
            style=self.mpf_style,
            volume=show_volume,
            addplot=addplots if addplots else None,
            title=title or '',
            figsize=(self.fig_width, self.fig_height),
            returnfig=True,
            tight_layout=True,
            scale_padding={'left': 0.1, 'top': 0.1, 'right': 1.0, 'bottom': 0.1},
        )
        
        # Draw order block rectangles manually
        if order_blocks and axes:
            ax_main = axes[0] if isinstance(axes, list) else axes
            self._draw_order_block_rectangles(ax_main, df, order_blocks)
        
        if save_path:
            fig.savefig(
                save_path,
                dpi=self.dpi,
                facecolor=config.charts.background,
                edgecolor='none',
                bbox_inches='tight',
                pad_inches=0,
            )
            plt.close(fig)
            logger.debug(f"Saved chart to {save_path}")
            return None
        
        if return_figure:
            return fig
        
        plt.close(fig)
        return None
    
    def _draw_order_block_rectangles(
        self,
        ax: plt.Axes,
        df: pd.DataFrame,
        order_blocks: List[OrderBlock],
    ) -> None:
        """
        Draw order block rectangles on the chart.
        
        Args:
            ax: Matplotlib axes
            df: OHLCV DataFrame
            order_blocks: List of order blocks
        """
        for ob in order_blocks:
            if ob.formation_timestamp not in df.index:
                continue
            
            start_idx = df.index.get_loc(ob.formation_timestamp)
            end_idx = len(df) - 1
            
            # Choose color based on OB type and status
            if ob.is_bullish():
                if ob.status == OrderBlockStatus.BROKEN:
                    color = '#26a69a'
                    alpha = 0.1
                else:
                    color = '#26a69a'
                    alpha = 0.3
            else:
                if ob.status == OrderBlockStatus.BROKEN:
                    color = '#ef5350'
                    alpha = 0.1
                else:
                    color = '#ef5350'
                    alpha = 0.3
            
            # Create rectangle
            rect = Rectangle(
                (start_idx - 0.5, ob.zone_low),
                end_idx - start_idx + 1,
                ob.zone_high - ob.zone_low,
                linewidth=1,
                edgecolor=color,
                facecolor=color,
                alpha=alpha,
            )
            ax.add_patch(rect)
    
    def _draw_fair_value_gaps(
        self,
        ax: plt.Axes,
        df: pd.DataFrame,
        fvgs: List[FairValueGap],
    ) -> None:
        """
        Draw Fair Value Gap zones on the chart.
        
        Uses diagonal hatch pattern to distinguish from OBs.
        """
        for fvg in fvgs:
            if fvg.index >= len(df):
                continue
            
            # FVGs extend from formation to end (or until filled)
            end_idx = len(df) - 1
            if fvg.filled:
                continue  # Don't show filled FVGs
            
            # Color based on type
            if fvg.fvg_type == FVGType.BULLISH:
                color = '#4fc3f7'  # Light blue for bullish FVG
            else:
                color = '#ff8a65'  # Light orange for bearish FVG
            
            rect = Rectangle(
                (fvg.index - 0.5, fvg.low),
                end_idx - fvg.index + 1,
                fvg.high - fvg.low,
                linewidth=1,
                edgecolor=color,
                facecolor=color,
                alpha=0.2,
                hatch='///',  # Diagonal hatch pattern
            )
            ax.add_patch(rect)
    
    def _draw_liquidity_sweeps(
        self,
        ax: plt.Axes,
        df: pd.DataFrame,
        sweeps: List[LiquiditySweep],
    ) -> None:
        """
        Draw liquidity sweep markers on the chart.
        
        Uses triangles to mark sweep locations.
        """
        for sweep in sweeps:
            if sweep.index >= len(df):
                continue
            
            # Draw marker at sweep point
            if sweep.liquidity_type == LiquidityType.BUY_SIDE:
                # Triangle pointing down (stops above were swept)
                marker = 'v'
                color = '#e91e63'  # Pink
                y_pos = sweep.sweep_price
            else:
                # Triangle pointing up (stops below were swept)
                marker = '^'
                color = '#00bcd4'  # Cyan
                y_pos = sweep.sweep_price
            
            ax.scatter(
                sweep.index,
                y_pos,
                marker=marker,
                s=100,
                c=color,
                alpha=0.8,
                zorder=5,
            )
    
    def render_with_advanced_features(
        self,
        df: pd.DataFrame,
        order_blocks: Optional[List[OrderBlock]] = None,
        fvgs: Optional[List[FairValueGap]] = None,
        sweeps: Optional[List[LiquiditySweep]] = None,
        show_volume: bool = True,
        save_path: Optional[Path] = None,
    ) -> Optional[plt.Figure]:
        """
        Render chart with all advanced features.
        
        Includes order blocks, FVGs, and liquidity sweeps.
        """
        df = self._prepare_data(df)
        
        fig, axes = mpf.plot(
            df,
            type='candle',
            style=self.mpf_style,
            volume=show_volume,
            figsize=(self.fig_width, self.fig_height),
            returnfig=True,
            tight_layout=True,
        )
        
        ax_main = axes[0] if isinstance(axes, list) else axes
        
        # Draw all features
        if order_blocks:
            self._draw_order_block_rectangles(ax_main, df, order_blocks)
        if fvgs:
            self._draw_fair_value_gaps(ax_main, df, fvgs)
        if sweeps:
            self._draw_liquidity_sweeps(ax_main, df, sweeps)
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, facecolor=config.charts.background)
            plt.close(fig)
            return None
        
        return fig

    def render_training_image(
        self,
        df: pd.DataFrame,
        order_blocks: Optional[List[OrderBlock]] = None,
        save_path: Optional[Path] = None,
    ) -> Optional[np.ndarray]:
        """
        Render a minimal chart image optimized for ML training.
        
        Removes titles, labels, and grid for cleaner input.
        
        Args:
            df: OHLCV DataFrame
            order_blocks: Order blocks to annotate
            save_path: Path to save image
            
        Returns:
            Numpy array of image if save_path is None
        """
        df = self._prepare_data(df)
        
        # Create clean style without decorations
        clean_style = mpf.make_mpf_style(
            base_mpf_style='nightclouds',
            marketcolors=mpf.make_marketcolors(
                up=config.charts.color_up,
                down=config.charts.color_down,
                edge='inherit',
                wick='inherit',
            ),
            facecolor=config.charts.background,
            figcolor=config.charts.background,
            gridstyle='',  # No grid
        )
        
        fig, axes = mpf.plot(
            df,
            type='candle',
            style=clean_style,
            volume=False,
            axisoff=True,
            figsize=(self.fig_width, self.fig_height),
            returnfig=True,
            tight_layout=True,
            scale_padding={'left': 0, 'top': 0, 'right': 0, 'bottom': 0},
        )
        
        # Draw order blocks
        if order_blocks and axes:
            ax_main = axes[0] if isinstance(axes, list) else axes
            self._draw_order_block_rectangles(ax_main, df, order_blocks)
        
        if save_path:
            fig.savefig(
                save_path,
                dpi=self.dpi,
                facecolor=config.charts.background,
                edgecolor='none',
                bbox_inches='tight',
                pad_inches=0,
            )
            plt.close(fig)
            
            # Resize to exact dimensions
            self._resize_image(save_path)
            return None
        
        # Convert to numpy array
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        
        return img_array
    
    def _resize_image(self, image_path: Path) -> None:
        """
        Resize image to exact target dimensions.
        
        Args:
            image_path: Path to image file
        """
        with Image.open(image_path) as img:
            if img.size != (self.width, self.height):
                img_resized = img.resize(
                    (self.width, self.height),
                    Image.Resampling.LANCZOS,
                )
                img_resized.save(image_path)
    
    def batch_render(
        self,
        df: pd.DataFrame,
        order_blocks: List[OrderBlock],
        output_dir: Path,
        window_size: Optional[int] = None,
        stride: int = 10,
    ) -> List[Path]:
        """
        Generate multiple chart images using sliding window.
        
        Args:
            df: Full OHLCV DataFrame
            order_blocks: All detected order blocks
            output_dir: Directory to save images
            window_size: Size of each window (default: candle_count)
            stride: Candles to advance between windows
            
        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        window_size = window_size or self.candle_count
        saved_files = []
        
        for start_idx in range(0, len(df) - window_size, stride):
            end_idx = start_idx + window_size
            window_df = df.iloc[start_idx:end_idx]
            
            # Filter order blocks to this window
            window_obs = [
                ob for ob in order_blocks
                if start_idx <= ob.formation_index < end_idx
            ]
            
            # Generate filename
            timestamp = window_df.index[-1].strftime('%Y%m%d_%H%M')
            filename = f"chart_{timestamp}_{start_idx}.png"
            save_path = output_dir / filename
            
            self.render_training_image(
                df=window_df,
                order_blocks=window_obs,
                save_path=save_path,
            )
            
            saved_files.append(save_path)
            
            if len(saved_files) % 100 == 0:
                logger.info(f"Rendered {len(saved_files)} charts...")
        
        logger.info(f"✓ Rendered {len(saved_files)} total charts to {output_dir}")
        return saved_files


if __name__ == "__main__":
    # Test chart rendering
    import numpy as np
    from ..order_blocks.detector import OrderBlockDetector
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=200, freq="15min")
    
    base_price = 40000
    prices = [base_price]
    for i in range(1, 200):
        change = np.random.randn() * 50 + (10 if i < 100 else -10)
        prices.append(prices[-1] + change)
    prices = np.array(prices)
    
    df = pd.DataFrame({
        "open": prices,
        "high": prices + np.random.uniform(20, 80, 200),
        "low": prices - np.random.uniform(20, 80, 200),
        "close": prices + np.random.uniform(-30, 30, 200),
        "volume": np.random.uniform(100, 1000, 200),
    }, index=dates)
    
    # Detect order blocks
    detector = OrderBlockDetector()
    order_blocks = detector.detect_order_blocks(df)
    
    # Render chart
    renderer = ChartRenderer(width=384, height=384)
    
    test_output = PROJECT_ROOT / "data" / "test_chart.png"
    test_output.parent.mkdir(parents=True, exist_ok=True)
    
    renderer.render_chart(
        df=df,
        order_blocks=order_blocks,
        save_path=test_output,
    )
    
    print(f"Saved test chart to {test_output}")
