-- ansys-study-runner schema. Run once in the Supabase SQL editor (or as a migration).
-- Row level security is enabled without policies: only the secret (service role) key has access.

create table public.studies (
  id uuid primary key default gen_random_uuid(),
  name text not null unique,
  description text,
  config jsonb not null,
  status text not null default 'active' check (status in ('active', 'paused', 'finished')),
  created_at timestamptz not null default now()
);

create table public.runs (
  id uuid primary key default gen_random_uuid(),
  study_id uuid not null references public.studies(id) on delete cascade,
  idx integer not null,
  phase text not null default 'doe',
  params jsonb not null,
  device text not null default 'any' check (device in ('any', 'cpu', 'gpu')),
  status text not null default 'pending' check (status in ('pending', 'running', 'done', 'failed', 'skipped')),
  attempts integer not null default 0,
  worker text,
  claimed_at timestamptz,
  heartbeat_at timestamptz,
  finished_at timestamptz,
  duration_s real,
  mesh_s real,
  solve_s real,
  cells integer,
  nodes integer,
  min_orth_quality real,
  max_skewness real,
  avg_skewness real,
  first_layer_height real,
  yplus_avg real,
  yplus_max real,
  cl real,
  cd real,
  cm real,
  converged boolean,
  iterations integer,
  error text,
  info jsonb,
  created_at timestamptz not null default now(),
  unique (study_id, idx)
);
create index runs_queue_idx on public.runs (study_id, status, idx);

create table public.polar_points (
  run_id uuid not null references public.runs(id) on delete cascade,
  aoa real not null,
  cl real,
  cd real,
  cm real,
  yplus_avg real,
  yplus_max real,
  iterations integer,
  converged boolean,
  primary key (run_id, aoa)
);

create table public.workers (
  name text primary key,
  device text not null,
  gpu text,
  host jsonb,
  current_run uuid references public.runs(id) on delete set null,
  last_seen timestamptz not null default now()
);

alter table public.studies enable row level security;
alter table public.runs enable row level security;
alter table public.polar_points enable row level security;
alter table public.workers enable row level security;

-- Atomically hand the next pending run of a study to a worker.
create or replace function public.claim_run(p_study text, p_worker text, p_device text)
returns setof public.runs
language plpgsql
security invoker
set search_path = ''
as $$
declare
  r public.runs;
begin
  select ru.* into r
  from public.runs ru
  join public.studies s on s.id = ru.study_id
  where s.name = p_study
    and s.status = 'active'
    and ru.status = 'pending'
    and (ru.device = 'any' or ru.device = p_device)
  order by ru.idx
  for update of ru skip locked
  limit 1;
  if not found then
    return;
  end if;
  update public.runs
     set status = 'running', worker = p_worker, claimed_at = now(), heartbeat_at = now(),
         attempts = attempts + 1
   where id = r.id
  returning * into r;
  return next r;
end;
$$;

-- Put runs back in the queue whose worker stopped sending heartbeats.
create or replace function public.requeue_stale(p_minutes integer default 30)
returns integer
language sql
security invoker
set search_path = ''
as $$
  with s as (
    update public.runs
       set status = case when attempts >= 3 then 'failed' else 'pending' end,
           error = coalesce(error, '') || case when attempts >= 3 then 'worker lost 3 times' else '' end,
           worker = null
     where status = 'running' and heartbeat_at < now() - make_interval(mins => p_minutes)
    returning 1
  )
  select count(*)::integer from s;
$$;

revoke execute on function public.claim_run(text, text, text) from public, anon, authenticated;
revoke execute on function public.requeue_stale(integer) from public, anon, authenticated;
grant execute on function public.claim_run(text, text, text) to service_role;
grant execute on function public.requeue_stale(integer) to service_role;

create view public.study_progress with (security_invoker = true) as
select s.name as study,
       count(*) filter (where r.status = 'done') as done,
       count(*) filter (where r.status = 'running') as running,
       count(*) filter (where r.status = 'pending') as pending,
       count(*) filter (where r.status = 'failed') as failed,
       round(avg(r.duration_s) filter (where r.status = 'done')::numeric, 1) as avg_run_s,
       max(r.finished_at) as last_finished
from public.studies s
left join public.runs r on r.study_id = s.id
group by s.name;
