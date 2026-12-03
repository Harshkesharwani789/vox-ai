import { useEffect, useRef } from 'react';

/** Draw microphone frequency data when recording; otherwise draw a quiet idle trace. */
export default function AudioVisualizer({ analyser, status }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;

    const context = canvas.getContext('2d');
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(width * pixelRatio));
    canvas.height = Math.max(1, Math.floor(height * pixelRatio));
    context.scale(pixelRatio, pixelRatio);

    const barCount = 52;
    const values = new Uint8Array(analyser ? analyser.frequencyBinCount : 64);
    let frameId;

    const draw = () => {
      context.clearRect(0, 0, width, height);
      if (analyser) analyser.getByteFrequencyData(values);

      const gap = 4;
      const barWidth = Math.max(2, (width - gap * (barCount - 1)) / barCount);
      const center = height / 2;

      for (let index = 0; index < barCount; index += 1) {
        let energy = 0;
        if (analyser) {
          const sourceIndex = Math.floor((index / barCount) * values.length * 0.72);
          energy = values[sourceIndex] / 255;
        }

        // Keep the idle trace subtle; actual microphone frequency data drives recording.
        const idleHeight = 5 + Math.sin(index * 0.38) ** 2 * 5;
        const barHeight = analyser ? 5 + energy * 58 : idleHeight;
        const x = index * (barWidth + gap);
        const y = center - barHeight / 2;
        const radius = Math.min(3, barWidth / 2);

        context.beginPath();
        context.roundRect(x, y, barWidth, barHeight, radius);
        context.fillStyle = analyser ? `rgba(232, 236, 232, ${0.38 + energy * 0.58})` : 'rgba(190, 198, 191, 0.32)';
        context.fill();
      }

      if (analyser) frameId = requestAnimationFrame(draw);
    };

    draw();
    return () => cancelAnimationFrame(frameId);
  }, [analyser, status]);

  return <canvas className="audio-visualizer" ref={canvasRef} aria-label="Audio waveform visualization" />;
}
