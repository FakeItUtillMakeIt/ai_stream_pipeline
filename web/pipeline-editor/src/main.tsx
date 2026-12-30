import React from 'react';
import ReactDOM from 'react-dom/client';
import '@xyflow/react/dist/style.css';
import './styles/theme.css';
import './styles/shell.css';
import './styles/login.css';
import './styles.css';
import './styles/editor.css';
import App from './App';
import PointerLight from './components/PointerLight';
import './styles/operations.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
    <PointerLight />
  </React.StrictMode>
);
