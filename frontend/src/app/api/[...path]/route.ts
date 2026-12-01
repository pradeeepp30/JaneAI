import type { NextRequest } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
type Context = { params: Promise<{path:string[]}> };

async function forward(request:NextRequest, context:Context) {
  const {path}=await context.params;
  const endpoint=path.join('/');
  if(!/^(health|models|benchmarks|model-downloads|forensics\/(compare|lens|stress)|cases(\/import|\/[a-f0-9]{32}(\/pdf)?)?|jobs(\/[a-f0-9]{32}(\/(explain|pdf))?)?)$/.test(endpoint)) return Response.json({detail:'Unknown API endpoint'},{status:404});
  try {
    const headers=new Headers();
    if(request.headers.has('content-type')) headers.set('content-type',request.headers.get('content-type')!);
    const init:RequestInit & {duplex?:'half'}={method:request.method,headers,cache:'no-store',signal:AbortSignal.timeout(600_000)};
    if(!['GET','HEAD'].includes(request.method)){init.body=request.body;init.duplex='half';}
    const response=await fetch(`${process.env.DETECTOR_API_URL||'http://127.0.0.1:8000'}/${endpoint}`,init);
    const outgoing = new Headers({'content-type':response.headers.get('content-type')||'application/json','cache-control':'no-store'});
    const disposition = response.headers.get('content-disposition');
    if(disposition) outgoing.set('content-disposition',disposition);
    return new Response(response.body,{status:response.status,headers:outgoing});
  }catch {
    return Response.json({detail:'The local inference API is unavailable or timed out. Start the Python API on port 8000 and retry.'},{status:503});
  }
}
export { forward as GET, forward as POST, forward as DELETE };
