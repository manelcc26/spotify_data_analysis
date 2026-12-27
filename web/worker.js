import {onRequestPost} from './functions/api/genres.js';
export default {
  fetch(request, env) {
    if (new URL(request.url).pathname === '/api/genres' && request.method === 'POST') return onRequestPost({request, env});
    return new Response('Not found', {status: 404});
  }
};
