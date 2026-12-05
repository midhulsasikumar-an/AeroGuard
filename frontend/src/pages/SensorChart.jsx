import { useEffect, useRef } from 'react';
import { lineDataset, baseOptions } from '../lib/chart';
import { Chart } from 'chart.js';

function SensorChart({ sensor, data, unit }) {
  const chartRef = useRef(null);

  useEffect(() => {
    const canvasId = `sensor-${unit}-${sensor}`;
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    if (chartRef.current) {
      chartRef.current.destroy();
    }

    chartRef.current = new Chart(ctx, {
      type: 'line',
      data: {
        datasets: [lineDataset(sensor.replace('sensor_', 'Sensor '), data, '#E7E4DC')],
      },
      options: baseOptions({
        scales: {
          x: { title: { display: true, text: 'Cycle' } },
          y: {
            title: { display: true, text: sensor.replace('_', ' ') },
            min: data.length ? Math.min(...data.map(d => d.y)) * 0.95 : 0,
            max: data.length ? Math.max(...data.map(d => d.y)) * 1.05 : 100,
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: ctx => `${ctx.parsed.y}`,
              title: items => `Cycle ${items[0].label}`,
            },
          },
          legend: { display: false },
        },
      }),
    });

    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [sensor, data, unit]);

  return (
    <div className="sensor-card">
      <canvas id={`sensor-${unit}-${sensor}`} className="sensor-canvas"></canvas>
    </div>
  );
}

export default SensorChart;