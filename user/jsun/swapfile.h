/* Scratch file through which MPI ranks hand their shot gathers to rank 0.

   Every rank writes its own shots into one shared file at fixed offsets and rank 0 reads them
   back once all ranks are done. With stdio, ranks on different nodes of a network file system
   (NFS, EFS) overwrite each other's partial pages whenever a shot does not end on a page
   boundary, and the result is silently wrong. MPI-IO makes concurrent writes to disjoint byte
   ranges well defined, and MPI_File_sync + MPI_Barrier + MPI_File_sync makes them visible to
   the reader. Every call is checked: a failure aborts the whole job instead of leaving a bad
   result behind. */
#ifndef _SWAPFILE_H
#define _SWAPFILE_H

#include <stdio.h>
#include <string.h>
#include <rsf.h>
#include <mpi.h>

#define SWAP_NAME "temswap.bin"

static void swap_fail(const char *what, int err)
{
	char msg[MPI_MAX_ERROR_STRING];
	int len=0;

	if (err==MPI_SUCCESS) {
		strcpy(msg, "short transfer");
	} else {
		MPI_Error_string(err, msg, &len);
	}
	sf_warning("%s: %s failed: %s", SWAP_NAME, what, msg);
	MPI_Abort(MPI_COMM_WORLD, 1);
}

/* collective; MPI_MODE_CREATE does not truncate, so a stale file is removed first */
static MPI_File swap_open(MPI_Comm comm, int cpuid)
{
	MPI_File fh;
	int err;

	if (cpuid==0) remove(SWAP_NAME);
	MPI_Barrier(comm);
	err=MPI_File_open(comm, SWAP_NAME, MPI_MODE_CREATE|MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
	if (err!=MPI_SUCCESS) swap_fail("open", err);
	return fh;
}

/* `offset` and `count` are in floats */
static void swap_write(MPI_File fh, long long offset, long long count, float *buf)
{
	MPI_Status status;
	int n=0, err;

	err=MPI_File_write_at(fh, (MPI_Offset)offset*sizeof(float), buf, (int)count, MPI_FLOAT, &status);
	if (err!=MPI_SUCCESS) swap_fail("write", err);
	MPI_Get_count(&status, MPI_FLOAT, &n);
	if (n!=(int)count) swap_fail("write", MPI_SUCCESS);
}

static void swap_read(MPI_File fh, long long offset, long long count, float *buf)
{
	MPI_Status status;
	int n=0, err;

	err=MPI_File_read_at(fh, (MPI_Offset)offset*sizeof(float), buf, (int)count, MPI_FLOAT, &status);
	if (err!=MPI_SUCCESS) swap_fail("read", err);
	MPI_Get_count(&status, MPI_FLOAT, &n);
	if (n!=(int)count) swap_fail("read", MPI_SUCCESS);
}

/* collective; call after the last write of every rank and before rank 0 reads */
static void swap_commit(MPI_File fh, MPI_Comm comm)
{
	int err;

	err=MPI_File_sync(fh);
	if (err!=MPI_SUCCESS) swap_fail("sync", err);
	MPI_Barrier(comm);
	err=MPI_File_sync(fh);
	if (err!=MPI_SUCCESS) swap_fail("sync", err);
}

/* collective; rank 0 removes the file once every rank has closed it */
static void swap_close(MPI_File *fh, MPI_Comm comm, int cpuid)
{
	int err;

	err=MPI_File_close(fh);
	if (err!=MPI_SUCCESS) swap_fail("close", err);
	if (cpuid==0) remove(SWAP_NAME);
	MPI_Barrier(comm);
}

#endif
