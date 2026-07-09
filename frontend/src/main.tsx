import { createRoot } from 'react-dom/client';
import '@fontsource-variable/dm-sans/wght.css';
import '@fontsource/barlow-semi-condensed/latin-600.css';
import '@fontsource/ibm-plex-mono/latin-500.css';
import './style.css';
import './workspace.css';
import App from './App';

createRoot(document.getElementById('root')!).render(<App />);
