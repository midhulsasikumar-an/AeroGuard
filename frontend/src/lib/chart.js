/**
 * AeroGuard Chart.js configuration helpers.
 *
 * All charts follow the design system:
 * - 1.5px lines, no area fills
 * - Hairline grid (#2A3037)
 * - Mono tick labels (IBM Plex Mono)
 * - Direct labels where possible
 * - No rounded bars
 * - Tooltips show units
 */
import { Chart } from 'chart.js';

// Configure Chart.js defaults
Chart.defaults.color = '#8B9199';
Chart.defaults.font.family = '"IBM Plex Mono", monospace';
Chart.defaults.font.size = 12;
Chart.defaults.plugins.legend.labels.font.family = '"IBM Plex Mono", monospace';
Chart.defaults.plugins.tooltip.titleFont = { family: '"IBM Plex Mono", monospace', size: 12 };
Chart.defaults.plugins.tooltip.bodyFont = { family: '"IBM Plex Mono", monospace', size: 12 };
Chart.defaults.scale.ticks.font = { family: '"IBM Plex Mono", monospace', size: 11 };
Chart.defaults.scale.title.font = { family: '"IBM Plex Mono", monospace', size: 12 };

/**
 * Base chart options applied to all charts.
 */
export function baseOptions(overrides = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: {
      mode: 'nearest',
      axis: 'x',
      intersect: false,
    },
    plugins: {
      legend: {
        display: true,
        position: 'top',
        labels: {
          color: '#8B9199',
          font: { family: '"IBM Plex Mono", monospace', size: 11 },
        },
      },
      tooltip: {
        backgroundColor: '#161A1E',
        titleColor: '#E7E4DC',
        bodyColor: '#E7E4DC',
        borderColor: '#2A3037',
        borderWidth: 1,
        padding: 8,
        cornerRadius: 2,
        displayColors: false,
      },
    },
    scales: {
      x: {
        grid: {
          color: '#2A3037',
          borderColor: '#2A3037',
          drawBorder: true,
          lineWidth: 1,
        },
        ticks: {
          color: '#E7E4DC',
          font: { family: '"IBM Plex Mono", monospace', size: 11 },
        },
        title: {
          display: true,
          color: '#8B9199',
          font: { family: '"IBM Plex Mono", monospace', size: 12 },
        },
      },
      y: {
        grid: {
          color: '#2A3037',
          borderColor: '#2A3037',
          drawBorder: true,
          lineWidth: 1,
        },
        ticks: {
          color: '#E7E4DC',
          font: { family: '"IBM Plex Mono", monospace', size: 11 },
        },
        title: {
          display: true,
          color: '#8B9199',
          font: { family: '"IBM Plex Mono", monospace', size: 12 },
        },
      },
    },
    ...overrides,
  };
}

/**
 * Line chart dataset config: 1.5px line, no fill, no point radius.
 */
export function lineDataset(label, data, borderColor, options = {}) {
  return {
    label,
    data,
    borderColor,
    backgroundColor: 'transparent',
    borderWidth: 1.5,
    fill: false,
    pointRadius: 0,
    pointHoverRadius: 4,
    tension: 0.1,
    ...options,
  };
}

/**
 * Bar dataset config: no rounded bars (borderRadius = 0).
 */
export function barDataset(label, data, backgroundColor, options = {}) {
  return {
    label,
    data,
    backgroundColor,
    borderWidth: 0,
    borderRadius: 0,
    ...options,
  };
}

/**
 * Format a tooltip callback that shows units.
 */
export function unitTooltip(unit) {
  return {
    callbacks: {
      label: ctx => `${ctx.parsed.y} ${unit}`,
      title: items => items.map(i => i.label).join(', '),
    },
  };
}

/**
 * Common reference line (horizontal) config.
 */
export function referenceLine(value, label, color = '#D9534F') {
  return {
    type: 'line',
    yMin: value,
    yMax: value,
    borderColor: color,
    borderWidth: 1.5,
    borderDash: [4, 4],
    label: {
      content: label,
      enabled: true,
      position: 'end',
      font: { family: '"IBM Plex Mono", monospace', size: 11 },
      color: color,
      backgroundColor: 'transparent',
    },
    point: false,
  };
}

export default {
  baseOptions,
  lineDataset,
  barDataset,
  unitTooltip,
  referenceLine,
};