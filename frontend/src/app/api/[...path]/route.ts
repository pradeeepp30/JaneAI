import type { NextRequest } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
type Context = { params: Promise<{path:string[]}> };

async function forward(request:NextRequest, context:Context) {
  const {path}=await context.params;
  if (path.some(segment => !/^[a-z0-9-]+$/.test(segment)))
    return Response.json({detail:'Unknown API endpoint'},{status:404});
  const endpoint=path.join('/');
  const service = /^(system\/(health|metrics)|auth\/(login|session|logout)|health|models|benchmarks|model-downloads|forensics\/(compare|lens|stress)|jobs(\/[a-f0-9]{32}(\/(explain|pdf|cancel|evidence|maps\/(trufor|catnet)\/(anomaly|reliability|tiled_anomaly)))?)?)$/;
  const cases = /^cases(\/(import|packages\/verify)|\/[a-f0-9]{32}(\/(pdf|attach|export|verify|compare|annotations|relationships|artifacts\/[a-f0-9]{32}|batches(\/[a-f0-9]{32}(\/(retry|cancel))?)?|evidence(\/[a-f0-9]{32}(\/(original|similar|runs\/[a-f0-9]{32}))?)?))?)?$/;
  if (!(service.test(endpoint)||cases.test(endpoint))) return Response.json({detail:'Unknown API endpoint'},{status:404});
  try {
    const upstream=new URL(process.env.DETECTOR_API_URL||'http://127.0.0.1:8000');
    if(!['http:','https:'].includes(upstream.protocol)||!['localhost','127.0.0.1','[::1]'].includes(upstream.hostname)||upstream.username||upstream.password)
      return Response.json({detail:'Local-only inference requires a loopback API.'},{status:403});
    const host=request.headers.get('host');
    const origin=request.headers.get('origin');
    const site=request.headers.get('sec-fetch-site');
    if(!host || !/^(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?$/i.test(host)
      || (site !== null && !['none','same-origin'].includes(site))
      || (origin !== null && origin !== request.nextUrl.protocol+'//'+host))
      return Response.json({detail:'Local same-origin access required.'},{status:403});
    const length=request.headers.get('content-length');
    const archive=['cases/import','cases/packages/verify'].includes(endpoint);
    const multipart=request.headers.get('content-type')?.split(';')[0].trim().toLowerCase()==='multipart/form-data';
    const limit=archive ? 48*1024**2 : multipart ? (endpoint==='jobs' ? Infinity : 48*1024**2+65536) : 256*1024;
    // Configurable job limits and streamed requests are enforced again by ASGI.
    if(length !== null && (!/^\d+$/.test(length) || Number(length)>limit))
      return Response.json({detail:'Request exceeds size limit.'},{status:413});
    const headers=new Headers();
    const key=request.headers.get('idempotency-key');
    if(key) headers.set('idempotency-key',key);
    const token=request.cookies.get('jane_session')?.value;
    if(token && /^[A-Za-z0-9_-]{43}$/.test(token)) headers.set('cookie','jane_session='+token);
    if(request.headers.has('content-type')) headers.set('content-type',request.headers.get('content-type')!);
    const init:RequestInit & {duplex?:'half'}={method:request.method,headers,cache:'no-store',signal:AbortSignal.any([request.signal,AbortSignal.timeout(600_000)])};
    if(!['GET','HEAD'].includes(request.method)){init.body=request.body;init.duplex='half';}
    const url=new URL(endpoint,upstream.origin+'/');
    if(endpoint.endsWith('/evidence')&&request.nextUrl.searchParams.get('include_gps')==='true') url.searchParams.set('include_gps','true');
    if (cases.test(endpoint)) {
      for (const key of ['q','status','sort','threshold','cross_case','confirm']) {
        const value=request.nextUrl.searchParams.get(key);
        if(value!==null) url.searchParams.set(key,value);
      }
    }
    const response=await fetch(url,{...init,redirect:'error'});
    const outgoing = new Headers({'content-type':response.headers.get('content-type')||'application/json','cache-control':'no-store','x-content-type-options':'nosniff'});
    if(endpoint==='auth/login'||endpoint==='auth/logout'){
      const cookie=response.headers.get('set-cookie');
      if(cookie?.startsWith('jane_session=')) outgoing.set('set-cookie',cookie.replace(/Path=\//i,'Path=/api'));
    }
    const correlation=response.headers.get('x-request-id');
    if(correlation) outgoing.set('x-request-id',correlation);
    const disposition = response.headers.get('content-disposition');
    if(disposition) outgoing.set('content-disposition',disposition);
    return new Response(response.body,{status:response.status,headers:outgoing});
  }catch {
    return Response.json({detail:'The local inference API is unavailable or timed out. Start the Python API on port 8000 and retry.'},{status:503});
  }
}
export { forward as GET, forward as POST, forward as DELETE, forward as PATCH };
