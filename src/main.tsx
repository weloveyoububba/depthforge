import {createRoot} from 'react-dom/client';
import App from './App.tsx';
import './index.css';

// Ask the browser to keep the downloaded AI model and saved files instead of clearing them when space runs low
try {
  void navigator.storage?.persist?.();
} catch {
  // Not supported: the browser decides on its own
}

createRoot(document.getElementById('root')!).render(<App />);
