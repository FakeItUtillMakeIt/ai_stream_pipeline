export type NavView = 'editor' | 'impl' | 'wall' | 'alerts';
export type DetailTab = 'overview' | 'metrics' | 'logs' | 'alerts';
export type AlertTab = 'records' | 'evidence' | 'stats';

export function detailsLink(id: string, tab: DetailTab = 'overview', fromEditor = false) {
  const params = new URLSearchParams({ id, tab });
  if (fromEditor) params.set('from', 'editor');
  return '#/impl?' + params;
}

export function alertsLink(pipeline = '', tab: AlertTab = 'records', uid = '') {
  const params = new URLSearchParams();
  if (pipeline) params.set('pipeline', pipeline);
  if (tab !== 'records') params.set('tab', tab);
  if (uid && tab === 'records') params.set('uid', uid);
  return '#/alerts' + (params.toString() ? '?' + params : '');
}

export function parseRoute(hash: string) {
  const [path, query] = hash.replace(/^#\/?/, '').split('?');
  const params = new URLSearchParams(query);
  const tab = params.get('tab');
  const id = params.get('id') || '';
  if (path === 'preview') {
    const redirect = tab === 'evidence' ? alertsLink(id, 'evidence')
      : detailsLink(id, tab === 'metrics' ? 'metrics' : 'overview');
    return { ...parseCurrent(redirect), redirect };
  }
  return { ...parseCurrent(hash), redirect: '' };
}

function parseCurrent(hash: string) {
  const [path, query] = hash.replace(/^#\/?/, '').split('?');
  const params = new URLSearchParams(query);
  const tab = params.get('tab');
  const view: NavView = path === 'impl' || path === 'wall' || path === 'alerts' ? path : 'editor';
  const detail: DetailTab = tab === 'metrics' || tab === 'logs' || tab === 'alerts' ? tab : 'overview';
  const center: AlertTab = tab === 'evidence' || tab === 'stats' ? tab : 'records';
  return { view, detail, center, id: params.get('id') || '', pipeline: params.get('pipeline') || '',
    fromEditor: params.get('from') === 'editor', selectFirst: view === 'impl' && params.has('id') && !params.get('id') };
}
