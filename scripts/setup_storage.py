from app.services.managed_runs import setup_storage
if __name__=='__main__':
    setup_storage()
    print('PostgreSQL run and checkpoint tables initialized.')
