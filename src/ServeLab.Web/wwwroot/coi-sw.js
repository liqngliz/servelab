// Cross-origin isolation for static hosting (GitHub Pages sends no COOP/COEP headers). Every same-origin response
// gets COOP/COEP, which enables SharedArrayBuffer and so multi-threaded onnxruntime-web: WASB on the CPU ran 3.9x
// faster on 4 threads than on 1 in WebKit (15 Dec 2026). Requests are passed through unchanged otherwise.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (event) => {
    const req = event.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    if (new URL(req.url).origin !== self.location.origin) return;
    event.respondWith((async () => {
        const res = await fetch(req);
        if (res.status === 0 || res.type === 'opaque' || res.type === 'opaqueredirect') return res;
        const headers = new Headers(res.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
    })());
});
